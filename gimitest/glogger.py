import sqlite3
import json
import pickle
import time
from collections import Counter
import math
from statistics import mean
import os
import hashlib
import multiprocessing.util
import sys
import warnings
import pandas as pd


_STEP_COLUMNS = "episode_id, step, state, action, next_state, reward, done, truncated, info, step_data, agent_selection, state_hash, action_hash, next_state_hash, reward_hash"
_INSERT_STEP = f"INSERT INTO steps ({_STEP_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
_CREATE_TABLES = ('''CREATE TABLE IF NOT EXISTS episodes (
                        id INTEGER PRIMARY KEY,
                        episode_data TEXT
                    )''',
                  '''CREATE TABLE IF NOT EXISTS steps (
                        episode_id INTEGER,
                        step INTEGER,
                        state BLOB,
                        action BLOB,
                        next_state BLOB,
                        reward BLOB,
                        done BOOLEAN,
                        truncated BOOLEAN,
                        info BLOB,
                        step_data BLOB,
                        agent_selection BLOB,
                        state_hash TEXT,
                        action_hash TEXT,
                        next_state_hash TEXT,
                        reward_hash TEXT,
                        PRIMARY KEY (episode_id, step),
                        FOREIGN KEY (episode_id) REFERENCES episodes(id)
                    )''')

# The open writers of this process
_OPEN_WRITERS = set()


def _close_writers_before_fork():
    # A child process created with fork() would inherit SQLite's in-memory state of the open
    # connections. Its own connections would then hold no real file locks, and the parent could
    # delete the database's WAL files while the child still writes to them. The writers are
    # reopened on their next use.
    for writer in list(_OPEN_WRITERS):
        if writer.pid == os.getpid():
            try:
                writer.close()
            except Exception as e:
                warnings.warn(f"GLogger could not write to '{writer.db_path}' before fork(): {e}")


os.register_at_fork(before=_close_writers_before_fork)


def _json_value(value):
    """Makes values in episode_data JSON serializable, e.g. numpy numbers and arrays."""
    for method in ("tolist", "item"):
        if hasattr(value, method):
            return getattr(value, method)()
    return str(value)


def _all_true(flags):
    """Combines done flags per agent (dict) or per environment (array) into one bool."""
    if isinstance(flags, dict):
        flags = list(flags.values())
    try:
        return bool(all(flags))
    except TypeError:  # A single flag
        return bool(flags)


class _Writer:
    """One process's connection to a GLogger database and the rows waiting to be written.

    Rows are buffered and written in short transactions, so several loggers (e.g. the GLogger
    copies in the sub-environments of a vector environment) can write to the same database at
    the same time.
    """

    def __init__(self, db_path, episode_ids, assign_ids):
        self.pid = os.getpid()
        self.db_path = db_path
        self.closed = False
        # isolation_level=None: transactions are managed explicitly in flush().
        # timeout: how long to wait while another process is writing.
        # check_same_thread=False: the finalizer may run in another thread.
        self.conn = sqlite3.connect(db_path, timeout=60, isolation_level=None, check_same_thread=False)
        # Without WAL, every commit waits for an fsync (~20 ms on a typical SSD). WAL with
        # synchronous=NORMAL keeps the database consistent; only an OS crash or power cut
        # can lose the most recent commits.
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass  # E.g. not supported by the file system; the default journal works, only slower
        self.conn.execute("PRAGMA synchronous=NORMAL")
        for create_table in _CREATE_TABLES:  # Also after delete_database()
            self.conn.execute(create_table)
        self.episode_ids = episode_ids  # Logger's episode number -> database id (kept by the GLogger)
        self.assign_ids = assign_ids    # False: database id = episode number; True: next free id
        self.steps = []          # Step rows; column 0 is the logger's own episode number
        self.episodes = []       # (logger's episode number, episode data as JSON)
        self.new_episodes = {}   # Episode numbers without a database id yet, in order of appearance
        _OPEN_WRITERS.add(self)

    def add_step(self, row):
        self.__register(row[0])
        self.steps.append(row)

    def add_episode(self, episode, episode_data_json):
        self.__register(episode)
        self.episodes.append((episode, episode_data_json))

    def __register(self, episode):
        if episode not in self.episode_ids:
            self.new_episodes.setdefault(episode, None)

    def flush(self):
        if not self.steps and not self.episodes:
            return
        conn = self.conn
        new_ids = {}
        conn.execute("BEGIN IMMEDIATE")
        try:
            for episode in self.new_episodes:
                if self.assign_ids:
                    episode_id = conn.execute("SELECT COALESCE(MAX(id) + 1, 0) FROM episodes").fetchone()[0]
                else:
                    episode_id = episode
                try:
                    conn.execute("INSERT INTO episodes (id) VALUES (?)", (episode_id,))
                except sqlite3.IntegrityError as e:
                    raise sqlite3.IntegrityError(
                        f"Episode {episode_id} is already in the database '{self.db_path}' (e.g. from an earlier "
                        "run). Delete it with delete_database() or log into another db_path.") from e
                new_ids[episode] = episode_id
            ids = {**self.episode_ids, **new_ids}
            conn.executemany(_INSERT_STEP, [(ids[row[0]],) + row[1:] for row in self.steps])
            # An episode can be stored twice (at termination and at the next reset); the first one counts
            conn.executemany("UPDATE episodes SET episode_data = ? WHERE id = ? AND episode_data IS NULL",
                             [(data, ids[episode]) for episode, data in self.episodes])
            conn.execute("COMMIT")
        except (sqlite3.IntegrityError, sqlite3.ProgrammingError, sqlite3.InterfaceError):
            # These rows can never be written: drop them instead of failing again at every flush
            self.__rollback()
            self.__clear()
            raise
        except BaseException:
            # E.g. the database stayed locked or the user interrupted: keep the rows for the next flush
            self.__rollback()
            raise
        self.episode_ids.update(new_ids)
        self.__clear()

    def __rollback(self):
        if self.conn.in_transaction:
            self.conn.execute("ROLLBACK")

    def __clear(self):
        self.steps.clear()
        self.episodes.clear()
        self.new_episodes.clear()

    def close(self):
        if self.closed:
            return
        try:
            self.flush()
        finally:
            self.closed = True
            self.conn.close()
            _OPEN_WRITERS.discard(self)


class GLogger:

    # Defaults for the per-process database state; copies made by pickle/deepcopy start without one.
    _db_writer = None
    _finalizer = None
    _steps_since_flush = 0
    _episode_ids = None
    _episode_ids_pid = None
    _assign_episode_ids = False  # True for copies, e.g. in the sub-environments of a vector environment

    def __init__(self, db_path, commit_interval=100):
        """Initializes the TestLogger object with the given database path.

        Logged data is written to the database at the end of every episode, every
        `commit_interval` steps, on `flush()`/`close()`, before reading, and when the program
        (or the worker process of a vector environment) exits. Episodes are stored under the
        GTest's episode numbers. Copies of a GLogger, e.g. one per sub-environment of a vector
        environment, can log into the same database at the same time; their episodes get the
        next free episode ids.
        """
        self.db_path = db_path
        self.commit_interval = commit_interval
        self.init_db()
        self.collected_reward = 0
        self.collected_actions = []
        self.times = []
        self.old_state = None
        self.agent_selection = None

    def _writer(self):
        """Returns this process's database writer, creating it on first use."""
        writer = self._db_writer
        if writer is not None and (writer.closed or writer.pid != os.getpid()):
            # Closed before a fork() (see _close_writers_before_fork), or inherited through one
            if writer.pid == os.getpid():
                self._finalizer.cancel()
            self._db_writer = self._finalizer = writer = None
        if writer is None:
            if self._episode_ids_pid != os.getpid():
                self._episode_ids, self._episode_ids_pid = {}, os.getpid()
            writer = self._db_writer = _Writer(self.db_path, self._episode_ids, self._assign_episode_ids)
            # Runs when the logger is garbage collected and when the process exits, also in worker
            # processes started by multiprocessing (which skip regular exit handlers)
            self._finalizer = multiprocessing.util.Finalize(self, writer.close, exitpriority=0)
            self._steps_since_flush = 0
        return writer

    def _query(self, sql, parameters=()):
        """Writes pending data, then runs a query on the database."""
        writer = self._writer()
        writer.flush()
        return writer.conn.execute(sql, parameters)

    def flush(self):
        """Writes all pending data to the database, where other loggers and processes can read it."""
        if self._db_writer is not None and self._db_writer.pid == os.getpid():
            self._db_writer.flush()
        self._steps_since_flush = 0

    def close(self):
        """Writes pending data and closes the database connection. The logger reopens it on next use."""
        writer, finalizer = self._db_writer, self._finalizer
        self._db_writer = self._finalizer = None  # Also if writing the pending data fails below
        if writer is not None and writer.pid == os.getpid():
            finalizer()  # Writes pending data and closes the connection

    def __getstate__(self):
        # A copy (pickle, deepcopy, a new process) gets its own connection, and its episodes get
        # the next free ids, so that it can log into the same database as the original.
        state = self.__dict__.copy()
        for key in ("_db_writer", "_finalizer", "_steps_since_flush", "_episode_ids", "_episode_ids_pid"):
            state.pop(key, None)
        state["_assign_episode_ids"] = True
        # The copy starts with its own episodes
        state.update(collected_reward=0, collected_actions=[], times=[])
        return state

    def pickle_to_hash_string(self, obj):
        # To pickle
        pickled = pickle.dumps(obj)
        # To hash
        hashed = hashlib.sha256(pickled).hexdigest()
        # To string
        return hashed

    def init_db(self):
        """Initializes the SQLite database and creates necessary tables."""
        self._writer()  # Opening the connection creates the tables


    def __calculate_entropy(self, values):
        """Calculates the entropy of a list of values."""
        value_counts = Counter(values)
        total_values = len(values)
        entropy = 0.0
        for count in value_counts.values():
            probability = count / total_values
            entropy -= probability * math.log2(probability)
        return entropy

    def __average_time_diff(self, timestamps):
        """Calculates the average time difference between consecutive timestamps."""
        time_diffs = [timestamps[i] - timestamps[i-1] for i in range(1, len(timestamps))]
        return mean(time_diffs) if time_diffs else None

    def episode_storage(self, episode, episode_data, agent_selection):
        """Stores episode data in the database and writes the episode's steps."""
        episode_data["collected_reward"] = float(self.collected_reward)
        try:
            episode_data["entropy_of_actions"] = self.__calculate_entropy(self.collected_actions)
            episode_data["number_of_unique_actions"] = len(set(self.collected_actions))
        except Exception as e:
            pass
            #print("Error in episode storage", e)
        episode_data["number_of_states"] = len(self.collected_actions) + 1
        episode_data["avg_time_per_step"] = self.__average_time_diff(self.times)
        try:
            self._writer().add_episode(episode, json.dumps(episode_data, default=_json_value))
        except Exception as e:
            pass
            #print("Error in episode storage", e)
        self.reset_episode_data()
        self.flush()



    def step_storage(self, episode, step, state, action, next_state, reward, done, truncated, info, step_data, agent_selection):
        current_time = time.time()
        self.times.append(current_time)

        # Pickle each value once and hash those bytes (same hashes as pickle_to_hash_string()).
        state_blob = pickle.dumps(state)
        action_blob = pickle.dumps(action)
        next_state_blob = pickle.dumps(next_state)
        reward_blob = pickle.dumps(reward)
        state_hash = hashlib.sha256(state_blob).hexdigest()
        action_hash = hashlib.sha256(action_blob).hexdigest()
        next_state_hash = hashlib.sha256(next_state_blob).hexdigest()
        reward_hash = hashlib.sha256(reward_blob).hexdigest()

        # Check if reward is from type defaultdict
        try:
            # Sum up all rewards (the summed reward is stored, the hash is of the original)
            reward = sum(reward.values())
            reward_blob = pickle.dumps(reward)
        except:
            pass
        # Check if all dones are True. As Python bools: SQLite would store e.g. numpy.bool_ (which
        # many environments return) as a blob, and a stored False (b'\x00') would read back as true.
        done, truncated = _all_true(done), _all_true(truncated)
        self._writer().add_step((
            episode, step, state_blob, action_blob, next_state_blob, reward_blob, done, truncated, pickle.dumps(info), pickle.dumps(step_data), pickle.dumps(agent_selection), state_hash, action_hash, next_state_hash, reward_hash
        ))

        self.collected_actions.append(action)
        try:
            self.collected_reward += reward
        except:
            pass

        self._steps_since_flush += 1
        if self._steps_since_flush >= self.commit_interval:
            self.flush()

    def delete_episode_step(self, episode, step):
        """Deletes a specific step from the database."""
        self._query("DELETE FROM steps WHERE episode_id = ? AND step = ?", (episode, step))

        


    def reset_episode_data(self):
        """Resets the collected data for a new episode."""
        self.collected_reward = 0
        self.collected_actions = []
        self.times = []

    def load_episode(self, episode):
        """Loads and returns the metadata for a specific episode (None while it is still running)."""
        row = self._query("SELECT episode_data FROM episodes WHERE id = ?", (episode,)).fetchone()
        return json.loads(row[0]) if row and row[0] is not None else None

    def load_episode_step(self, episode, step):
        """Loads and returns the data for a specific step of an episode."""
        row = self._query(f"SELECT {_STEP_COLUMNS} FROM steps WHERE episode_id = ? AND step = ?", (episode, step)).fetchone()
        return None if row is None else self.__step_dict(row)

    @staticmethod
    def __step_dict(row):
        data_dict = {}
        data_dict["episode_id"] = row[0]
        data_dict["step"] = row[1]
        data_dict["state"] = pickle.loads(row[2])
        data_dict["action"] = pickle.loads(row[3])
        data_dict["next_state"] = pickle.loads(row[4])
        data_dict["reward"] = pickle.loads(row[5])
        data_dict["done"] = row[6]
        data_dict["truncated"] = row[7]
        data_dict["info"] = pickle.loads(row[8])
        data_dict["step_data"] = pickle.loads(row[9])
        data_dict["agent_selection"] = pickle.loads(row[10])
        data_dict["state_hash"] = row[11]
        data_dict["action_hash"] = row[12]
        data_dict["next_state_hash"] = row[13]
        data_dict["reward_hash"] = row[14]
        return data_dict

    def count_episodes(self):
        """Returns the total number of (finished) episodes stored in the database."""
        return self._query("SELECT COUNT(*) FROM episodes WHERE episode_data IS NOT NULL").fetchone()[0]

    def count_episode_steps(self, episode):
        """Returns the number of steps in a specified episode."""
        return self._query("SELECT COUNT(*) FROM steps WHERE episode_id = ?", (episode,)).fetchone()[0]

    def __finished_episodes(self, start_episode, end_episode):
        """Returns the ids of the finished episodes with start_episode <= id < end_episode (None: no limit)."""
        rows = self._query("SELECT id FROM episodes WHERE episode_data IS NOT NULL AND id >= ? AND id < ? ORDER BY id",
                           (start_episode, sys.maxsize if end_episode is None else end_episode))
        return [row[0] for row in rows]

    def delete_database(self):
        """Closes the connection and deletes the SQLite database file."""
        self.close()
        for path in (self.db_path, self.db_path + "-wal", self.db_path + "-shm"):
            if os.path.exists(path):
                os.remove(path)

    def own_episode_storage(self, episode, episode_data, agent_selection):
        """
        Override this method to store the test result.
        """
        pass

    def own_step_storage(self, episode, step, state, action,  next_state, reward, done, truncated, info, step_data, agent_selection):
        """
        Override this method to store the test result.
        """
        pass

    def __find_value_of_key_in_dictionary(self, dictionary, key):
        if key in dictionary:
            return dictionary[key]
        else:
            for k, v in dictionary.items():
                if isinstance(v, dict):
                    item = self.__find_value_of_key_in_dictionary(v, key)
                    if item is not None:
                        return item


    def create_episode_dataset(self, keys, filepath=None, start_episode=0, end_episode=None):
        data = []

        for episode in self.__finished_episodes(start_episode, end_episode):
            try:
                episode_dict = self.load_episode(episode)
                episode_data = {key: self.__find_value_of_key_in_dictionary(episode_dict, key) for key in keys}
                data.append(episode_data)
            except Exception as e:
                print(f"Error in episode {episode}: {e}")
                continue

        # Convert the list of dictionaries to a Pandas DataFrame
        dataset = pd.DataFrame(data)

        # Optionally save the dataset to a file (e.g., as a CSV file)
        if filepath:
            dataset.to_csv(filepath, index=False)

        return dataset

    def create_step_dataset(self, filepath=None, start_episode=0, end_episode=None, start_step=0, end_step=None):
        data = []

        for episode in self.__finished_episodes(start_episode, end_episode):
            rows = self._query(f"SELECT {_STEP_COLUMNS} FROM steps WHERE episode_id = ? AND step >= ? AND step < ? ORDER BY step",
                               (episode, start_step, sys.maxsize if end_step is None else end_step)).fetchall()
            for row in rows:
                try:
                    data.append(self.__step_dict(row))
                except Exception as e:
                    print(f"Error in episode {episode}, step {row[1]}: {e}")
                    continue

        # Convert the list of dictionaries to a Pandas DataFrame
        dataset = pd.DataFrame(data)

        # Optionally save the dataset to a file (e.g., as a CSV file)
        if filepath:
            dataset.to_csv(filepath, index=False)

        return dataset