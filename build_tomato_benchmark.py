from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path('data/external/tomato_benchmark_source') / 'IoT Dataset from an Evolving Tomato Cultivation Te'
OUT = Path('data/processed/tomato_valve_benchmark.csv')
HORIZON_MS = 30 * 60 * 1000
parts = []

for year in (2023, 2024, 2025):
    folder = ROOT / str(year)
    soil = pd.read_csv(folder / f'soil{year}.csv')
    valve_name = 'valve_controller' if year > 2023 else 'water_valve'
    valve = pd.read_csv(folder / f'{valve_name}{year}.csv')
    soil = soil.rename(columns={'ts_generation': 'timestamp_ms'})
    valve = valve.rename(columns={'ts_generation': 'valve_timestamp_ms'})
    soil['timestamp'] = pd.to_datetime(soil.timestamp_ms, unit='ms', utc=True)
    soil['season'] = year
    rows = []
    for line, s in soil.groupby('line', sort=False):
        # Average co-located sensors (2025 has two depths) at exact timestamp.
        s = s.groupby('timestamp', as_index=False).agg(
            electrical_conductivity=('electrical_conductivity', 'mean'),
            humidity=('humidity', 'mean'), temperature=('temperature', 'mean'))
        v = valve[valve.line == line].sort_values('valve_timestamp_ms').copy()
        v['opened'] = (v.valve_state == 1) & (v.valve_state.shift(1).fillna(0) == 0)
        event_times = v.loc[v.opened, 'valve_timestamp_ms'].to_numpy(dtype='int64')
        t = (s.timestamp.astype('datetime64[ns, UTC]').astype('int64').to_numpy() // 1_000_000)
        idx = event_times.searchsorted(t, side='right')
        valid = idx < len(event_times)
        delta_ms = np.full(len(s), -1, dtype='int64')
        delta_ms[valid] = event_times[idx[valid]] - t[valid]
        s['valve_opens_next_30min'] = ((delta_ms > 0) & (delta_ms <= HORIZON_MS)).astype('int8')
        next_ms = np.full(len(s), -1, dtype='int64')
        next_ms[valid] = event_times[idx[valid]]
        s['next_valve_open'] = pd.to_datetime(pd.Series(next_ms).where(next_ms >= 0), unit='ms', utc=True).to_numpy()
        s['line'] = line
        s['season'] = year
        rows.append(s)
    parts.append(pd.concat(rows, ignore_index=True))

result = pd.concat(parts, ignore_index=True).sort_values(['season', 'line', 'timestamp'])
OUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUT, index=False)
print('output', OUT, 'rows', len(result), 'positives', int(result.valve_opens_next_30min.sum()))
print(result.groupby(['season', 'line']).valve_opens_next_30min.agg(['size', 'sum']).to_string())
print('missing features', result[['electrical_conductivity', 'humidity', 'temperature']].isna().sum().to_dict())



