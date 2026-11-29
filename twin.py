from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TZ = 'Asia/Kuwait'
DT = 0.25
BAND = (23.0, 26.0)
ROOMS = (
    ('R01', 'Room A', 20, .28, 1.15, 1.4, 4.1),
    ('R02', 'Room B', 40, .40, 1.65, 2.0, 6.2),
    ('R03', 'Lab A', 20, .33, 1.38, 1.8, 5.4),
)
FEATURES = ['capacity', 'outdoor_c', 'temperature_c', 'occupancy_persons',
            'energy_kwh', 'recent_kwh', 'next_bookings', 'clock_sin', 'clock_cos']
START = pd.Timestamp('2026-10-04', tz=TZ)
VALID = START + pd.Timedelta(days=42)
TEST = START + pd.Timedelta(days=56)
END = START + pd.Timedelta(days=70)


@dataclass(frozen=True)
class Room:
    room_id: str
    name: str
    capacity: int
    ua: float
    thermal_mass: float
    solar_peak: float
    equipment_peak: float


def power_step(indoor, outdoor, solar, count, room, setpoint, enabled):
    """Advance one interval using a lumped sensible-heat balance."""
    plug = .20 + min(count / room.capacity, 1) * room.equipment_peak / 4
    gains = room.ua * (outdoor - indoor) + solar + .075 * count + plug
    cooling = np.clip(gains + room.thermal_mass * (indoor - setpoint) / DT,
                      0, room.equipment_peak * 3.2) if enabled else 0.0
    power = .18 + cooling / 3.2 if enabled else 0.0
    return indoor + DT * (gains - cooling) / room.thermal_mass, power


def simulate():
    rng = np.random.default_rng(61416)
    clock = pd.date_range(START, END, freq='15min', inclusive='left')
    h = clock.hour.to_numpy() + clock.minute.to_numpy() / 60
    day = np.arange(len(clock)) // 96
    weather = 32 + 5 * np.sin(np.pi * (h - 8) / 12) + 2 * np.sin(day / 5) - day * .105
    weather += rng.normal(0, .25, len(clock))
    solar = np.maximum(0, np.sin(np.pi * (h - 6) / 12))
    weekday = ~clock.dayofweek.isin([4, 5])
    observations, bookings, attendance = [], [], []
    for offset, values in enumerate(ROOMS):
        room = Room(*values)
        booked = weekday & (
            ((h >= 8 + offset * .5) & (h < 10 + offset * .5))
            | ((h >= 11 + offset * .25) & (h < 13))
            | ((h >= 14) & (h < 16 - offset * .25))
        )
        near = sum(pd.Series(booked).shift(-lead, fill_value=False).to_numpy(dtype=int)
                   for lead in range(1, 5))
        counts = np.where(booked, rng.integers(round(room.capacity * .45), room.capacity + 1, len(clock)), 0)
        arrivals = (rng.random(len(clock)) < .018) & weekday & (h >= 8) & (h < 18) & ~booked
        counts[arrivals] = rng.integers(1, 5, arrivals.sum())
        base_t = scenario_t = 26.0
        for i, time in enumerate(clock):
            count, scheduled, outdoor = int(counts[i]), bool(booked[i]), float(weather[i])
            fixed = bool(weekday[i] and 7.5 <= h[i] < 18)
            aware = bool(count or scheduled or near[i])
            fixed_temp, base_kw = power_step(base_t, outdoor, solar[i] * room.solar_peak,
                                              count, room, 24.0, fixed)
            if aware:
                action = 'Maintain cooling' if count else 'Prepare for class'
            else:
                action = 'Review setback'
            scenario_temp, scenario_kw = power_step(scenario_t, outdoor, solar[i] * room.solar_peak,
                                                      count, room, 24.0, aware)
            rh = np.clip(51 - .8 * (fixed_temp - 24) + rng.normal(0, 1.1), 25, 75)
            key = (room.room_id, time.isoformat())
            bookings.append((*key, int(scheduled)))
            attendance.append((*key, count))
            observations.append((*key, outdoor, fixed_temp, float(rh), base_kw, base_kw * DT,
                                  scenario_temp, scenario_kw * DT, action))
            base_t, scenario_t = fixed_temp, scenario_temp
    return observations, bookings, attendance


def build_database(path):
    observations, bookings, attendance = simulate()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('PRAGMA foreign_keys = ON')
        db.executescript("""
            CREATE TABLE rooms (room_id TEXT PRIMARY KEY, name TEXT NOT NULL,
                                capacity INTEGER NOT NULL CHECK (capacity > 0));
            CREATE TABLE telemetry (
              room_id TEXT REFERENCES rooms, timestamp TEXT, outdoor_c REAL, temperature_c REAL,
              humidity_pct REAL, power_kw REAL, energy_kwh REAL, scenario_temp_c REAL,
              scenario_kwh REAL, decision TEXT, PRIMARY KEY (room_id, timestamp)
            );
            CREATE TABLE timetable (room_id TEXT REFERENCES rooms, timestamp TEXT,
              booked INTEGER CHECK (booked IN (0, 1)), PRIMARY KEY (room_id, timestamp));
            CREATE TABLE attendance (room_id TEXT REFERENCES rooms, timestamp TEXT,
              occupancy_persons INTEGER CHECK (occupancy_persons >= 0), PRIMARY KEY (room_id, timestamp));
        """)
        db.executemany('INSERT INTO rooms VALUES (?, ?, ?)', [r[:3] for r in ROOMS])
        db.executemany('INSERT INTO telemetry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', observations)
        db.executemany('INSERT INTO timetable VALUES (?, ?, ?)', bookings)
        db.executemany('INSERT INTO attendance VALUES (?, ?, ?)', attendance)


class RoomRepository:
    def __init__(self, path: Path):
        self.path = path

    def read(self, start, stop, room_id=None):
        sql = """
            SELECT t.*, r.name, r.capacity, b.booked, a.occupancy_persons
            FROM telemetry t JOIN rooms r USING (room_id)
            LEFT JOIN timetable b USING (room_id, timestamp)
            LEFT JOIN attendance a USING (room_id, timestamp)
            WHERE t.timestamp >= ? AND t.timestamp < ?
        """
        args = [start.isoformat(), stop.isoformat()]
        if room_id is not None:
            sql += ' AND t.room_id = ?'
            args.append(room_id)
        with closing(sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)) as db:
            frame = pd.read_sql_query(sql + ' ORDER BY t.timestamp, t.room_id', db, params=args)
        frame['timestamp'] = pd.to_datetime(frame.timestamp, utc=True).dt.tz_convert(TZ)
        return frame


def comfort_status(temp, count):
    if pd.isna(temp) or pd.isna(count):
        return 'Data unavailable'
    if count == 0:
        return 'Unoccupied'
    if temp < BAND[0]:
        return 'Cool risk'
    if temp > BAND[1]:
        return 'Warm risk'
    return 'Within demo band'


def model_frame(frame):
    frame = frame.sort_values(['room_id', 'timestamp']).copy()
    by_room = frame.groupby('room_id', sort=False)
    frame['recent_kwh'] = sum(by_room.energy_kwh.shift(i) for i in range(4))
    frame['next_bookings'] = sum(by_room.booked.shift(-i) for i in range(1, 5))
    frame['target'] = sum(by_room.energy_kwh.shift(-i) for i in range(1, 5))
    frame['target_end'] = by_room.timestamp.shift(-4)
    hour = frame.timestamp.dt.hour + frame.timestamp.dt.minute / 60
    frame['clock_sin'] = np.sin(2 * np.pi * hour / 24)
    frame['clock_cos'] = np.cos(2 * np.pi * hour / 24)
    return frame.dropna(subset=FEATURES + ['target', 'target_end'])


class EnergyForecast:
    def __init__(self, frame):
        data = model_frame(frame)
        train = data[data.target_end < VALID]
        valid = data[(data.timestamp >= VALID) & (data.target_end < TEST)]
        self.test = data[data.timestamp >= TEST].copy()
        candidates = {
            'Ridge regression': make_pipeline(StandardScaler(), Ridge(alpha=6)),
            'Random forest': RandomForestRegressor(n_estimators=48, max_depth=13,
                                                    min_samples_leaf=4, random_state=61416),
        }
        self.validation_mae = {}
        for name, model in candidates.items():
            model.fit(train[FEATURES], train.target)
            self.validation_mae[name] = mean_absolute_error(valid.target, model.predict(valid[FEATURES]).clip(0))
        self.name = min(self.validation_mae, key=self.validation_mae.get)
        self.model = candidates[self.name]
        self.test['forecast'] = self.model.predict(self.test[FEATURES]).clip(0)
        self.test['persistence'] = self.test.recent_kwh
        self.metrics = {}
        for label, column in [(self.name, 'forecast'), ('Persistence', 'persistence')]:
            y = self.test.target
            pred = self.test[column]
            nonzero = y > 1e-9
            self.metrics[label] = {
                'MAE (kWh)': mean_absolute_error(y, pred),
                'RMSE (kWh)': root_mean_squared_error(y, pred),
                'R²': r2_score(y, pred),
                'MAPE on positive targets (%)': float((abs(y[nonzero] - pred[nonzero]) / y[nonzero]).mean() * 100),
            }
        self.positive_targets = int((self.test.target > 1e-9).sum())

    def at(self, room_id, timestamp):
        return self.test[(self.test.room_id == room_id) & (self.test.timestamp == timestamp)]


def advise(current, following):
    if (len(following) != 4 or following.booked.isna().any()
            or pd.isna(current.occupancy_persons) or pd.isna(current.booked)
            or pd.isna(current.temperature_c)):
        return 'Hold for review', 'Required readings or upcoming timetable slots are unavailable.'
    if current.occupancy_persons > 0:
        status = comfort_status(current.temperature_c, current.occupancy_persons)
        reason = 'The room is occupied.'
        if status != 'Within demo band':
            reason += ' The reading is outside the demo temperature band. Check local conditions.'
        return 'Maintain cooling', reason
    if current.booked or following.booked.any():
        return 'Prepare for class', 'The timetable shows a booking in the current slot or next hour.'
    return 'Review setback', 'The room is empty and the timetable is clear for the next hour.'


def run_scenario(current, future, *, setpoint, occupancy, ac_power, automatic):
    """Compare a what-if run and the fixed schedule under the same inputs."""
    room = next(Room(*values) for values in ROOMS if values[0] == current.room_id)
    if not 18 <= setpoint <= 28 or not 0 <= occupancy <= room.capacity:
        raise ValueError('Setpoint or occupancy is outside the simulation range.')

    interval = pd.Timedelta(minutes=15)
    expected = pd.date_range(current.timestamp + interval, periods=4, freq=interval)
    weather = future.set_index('timestamp').reindex(expected)
    if pd.isna(current.temperature_c) or weather.outdoor_c.isna().any():
        raise ValueError('A complete next hour of simulated weather is required.')

    bookings = future.set_index('timestamp').booked
    reference_temp = scenario_temp = float(current.temperature_c)
    results = []
    for timestamp, row in weather.iterrows():
        hour = timestamp.hour + timestamp.minute / 60
        solar = max(0.0, np.sin(np.pi * (hour - 6) / 12)) * room.solar_peak
        fixed_enabled = timestamp.dayofweek not in (4, 5) and 7.5 <= hour < 18
        reference_temp, reference_kw = power_step(
            reference_temp, row.outdoor_c, solar, occupancy, room, 24.0, fixed_enabled,
        )

        if not ac_power:
            enabled, decision = False, 'AC off by user'
        elif not automatic:
            enabled, decision = True, 'Manual cooling enabled'
        else:
            upcoming = bookings.reindex(pd.date_range(timestamp + interval, periods=4, freq=interval))
            conditions = pd.Series({'booked': row.booked, 'occupancy_persons': occupancy,
                                    'temperature_c': scenario_temp})
            decision, _ = advise(conditions, pd.DataFrame({'booked': upcoming}))
            enabled = decision != 'Review setback'
            if decision == 'Hold for review':
                decision = 'Keep cooling enabled · timetable incomplete'

        scenario_temp, scenario_kw = power_step(
            scenario_temp, row.outdoor_c, solar, occupancy, room, setpoint, enabled,
        )
        results.append({
            'timestamp': timestamp,
            'reference_temp_c': reference_temp,
            'scenario_temp_c': scenario_temp,
            'reference_kw': reference_kw,
            'scenario_kw': scenario_kw,
            'reference_kwh': reference_kw * DT,
            'scenario_kwh': scenario_kw * DT,
            'cooling_enabled': enabled,
            'decision': decision,
        })
    return pd.DataFrame(results)


def compare_day(frame):
    occupied = frame.occupancy_persons > 0
    hits = []
    for column in ('temperature_c', 'scenario_temp_c'):
        valid = occupied & frame[column].notna()
        hits.append(float(frame.loc[valid, column].between(*BAND).mean() * 100) if valid.any() else None)
    base, scenario = frame.energy_kwh.sum(), frame.scenario_kwh.sum()
    saving = (base - scenario) / base * 100 if base > 0 else None
    return base, scenario, saving, *hits
