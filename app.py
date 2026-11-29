from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from twin import (BAND, END, START, TEST, TZ, EnergyForecast, RoomRepository,
                  advise, compare_day, comfort_status, run_scenario)

st.set_page_config(page_title='AUM Campus Energy Twin', layout='wide')

TEAL, BLUE, AMBER = '#45dfbd', '#8faaff', '#ffd071'
BASE = Path(__file__).resolve().parent
SETPOINT_MIN, SETPOINT_MAX, SETPOINT_STEP = 18.0, 28.0, 0.5


@st.cache_resource
def forecast_model():
    return EnergyForecast(RoomRepository(BASE / 'campus_demo.sqlite').read(START, END))


@st.cache_data
def records(start, end, room_id=None):
    return RoomRepository(BASE / 'campus_demo.sqlite').read(start, end, room_id)


def local_time(day):
    return pd.Timestamp(day, tz=TZ)


def go_to(page, room=None):
    st.session_state.screen = page
    if room:
        st.session_state.room = room


def amount(x, fmt='.2f', unit=''):
    return f'{x:{fmt}}{unit}' if pd.notna(x) else 'Unavailable'


def chart(frame, curves, y_label, *, band=False, cursor=None):
    fig = go.Figure()
    times = frame.timestamp.dt.tz_localize(None)
    for col, label, color, dash, shape in curves:
        fig.add_trace(go.Scatter(x=times, y=frame[col], name=label, mode='lines',
                                 line={'color': color, 'width': 2.4, 'dash': dash, 'shape': shape},
                                 connectgaps=False))
    if band:
        fig.add_hrect(y0=BAND[0], y1=BAND[1], line_width=0, fillcolor=TEAL, opacity=.12,
                      annotation_text='Demo band')
    if cursor is not None:
        fig.add_vline(x=cursor.tz_localize(None), line_dash='dot', line_color='#acbdda')
    fig.update_layout(height=270, margin=dict(l=12, r=15, t=10, b=12), hovermode='x unified',
                      yaxis_title=y_label, xaxis_title='Kuwait time', legend=dict(orientation='h', y=1.14),
                      font=dict(size=13))
    fig.update_xaxes(tickformat='%H:%M')
    st.plotly_chart(fig, width='stretch', config={'displaylogo': False})


def scenario_settings(current):
    key = f'scenario_{current.room_id}'
    settings = st.session_state.get(key)
    if settings is None or settings['timestamp'] != current.timestamp:
        count = current.occupancy_persons
        settings = {'timestamp': current.timestamp, 'setpoint': 24.0,
                    'occupancy': int(count) if pd.notna(count) else 0,
                    'ac_power': True, 'automatic': True}
        st.session_state[key] = settings
    return key, settings


def update_setting(key, field, widget):
    st.session_state[key][field] = st.session_state[widget]


def adjust_setpoint(key, change):
    settings = st.session_state[key]
    settings['setpoint'] = min(SETPOINT_MAX, max(SETPOINT_MIN, settings['setpoint'] + change))


def setpoint_buttons(room_name, key, setpoint):
    st.caption('Temperature setpoint')
    less, number, more = st.columns([1, 2, 1], vertical_alignment='center')
    less.button('−', key='lower_' + key, help=f'Lower {room_name} setpoint by 0.5 °C',
                on_click=adjust_setpoint, args=(key, -SETPOINT_STEP),
                disabled=setpoint <= SETPOINT_MIN, width='stretch')
    number.write(f'**{setpoint:.1f} °C**')
    more.button('+', key='raise_' + key, help=f'Raise {room_name} setpoint by 0.5 °C',
                on_click=adjust_setpoint, args=(key, SETPOINT_STEP),
                disabled=setpoint >= SETPOINT_MAX, width='stretch')


def occupancy_slider(current, key, settings):
    widget = 'headcount_' + key
    st.session_state[widget] = settings['occupancy']
    st.slider('Manual occupancy (people)', min_value=0, max_value=int(current.capacity),
              key=widget, on_change=update_setting, args=(key, 'occupancy', widget))


def scenario_steps(current, settings):
    interval = pd.Timedelta(minutes=15)
    cursor = current.timestamp
    future = records(cursor + interval, cursor + 9 * interval, current.room_id)
    return run_scenario(current, future, setpoint=settings['setpoint'],
                        occupancy=settings['occupancy'], ac_power=settings['ac_power'],
                        automatic=settings['automatic'])


def overview(snapshot, day):
    st.subheader('Room overview')
    st.caption('Room cards simulate cooling. The campus summary shows stored readings for the selected time.')
    occupied = snapshot.occupancy_persons.sum()
    capacity = snapshot.capacity.sum()
    campus_energy = day.energy_kwh.sum()
    metrics = st.columns(4)
    metrics[0].metric('Cooling power', f'{snapshot.power_kw.sum():.2f} kW')
    metrics[1].metric('Room use', f'{occupied:.0f} / {capacity:.0f}')
    metrics[2].metric('Mean indoor humidity', f'{snapshot.humidity_pct.mean():.1f}% RH')
    metrics[3].metric('Fixed-schedule energy · selected day', f'{campus_energy:.2f} kWh')
    for panel, (_, row) in zip(st.columns(3), snapshot.iterrows()):
        with panel.container(border=True):
            st.caption(row.room_id)
            st.subheader(row['name'])
            key, settings = scenario_settings(row)
            try:
                steps = scenario_steps(row, settings)
            except ValueError as error:
                steps = None
                st.metric('Simulated temperature after 1 hour', 'Unavailable')
                st.caption(str(error))
            else:
                temperature = steps.iloc[-1].scenario_temp_c
                st.metric('Simulated temperature after 1 hour', amount(temperature, '.1f', ' °C'))
                status = comfort_status(temperature, settings['occupancy'])
                st.write(f'**{status}**')

            starting_temperature = amount(row.temperature_c, '.1f', ' °C')
            stored_occupancy = amount(row.occupancy_persons, '.0f', f' / {row.capacity} people')
            st.caption(f'Starts at {starting_temperature} · Stored occupancy {stored_occupancy} · {row.humidity_pct:.1f}% RH')
            setpoint_buttons(row['name'], key, settings['setpoint'])
            occupancy_slider(row, key, settings)
            if steps is not None:
                st.caption(f'**Simulated next hour** · {steps.scenario_kwh.sum():.2f} kWh')
                st.caption(f'First interval · {steps.iloc[0].scenario_kw:.2f} kW')
            st.button(f'Open {row["name"]}', key=f'open_{row.room_id}', on_click=go_to,
                      args=('Room detail', row.room_id), width='stretch')
    st.subheader('Cooling history')
    aggregate = day.groupby('timestamp', as_index=False).power_kw.sum()
    chart(aggregate, [('power_kw', 'All rooms', TEAL, 'solid', 'linear')], 'Cooling power (kW)',
          cursor=snapshot.timestamp.iloc[0])


def detail(current, day, cursor, room_id):
    st.subheader(f'Room detail · {current["name"]}')
    a, b, c, d = st.columns(4)
    a.metric('Indoor temperature', amount(current.temperature_c, '.1f', ' °C'))
    b.metric('Relative humidity', amount(current.humidity_pct, '.1f', '% RH'))
    c.metric('Occupancy', amount(current.occupancy_persons, '.0f', f' / {int(current.capacity)}'))
    d.metric('Cooling power', amount(current.power_kw, '.2f', ' kW'))
    st.caption(f'{comfort_status(current.temperature_c, current.occupancy_persons)} · '
               f'{"Booked" if current.booked == 1 else "No booking" if current.booked == 0 else "Booking unknown"}')
    a, b, _ = st.columns([1, 1, 2])
    a.button('View recommendations', on_click=go_to, args=('Recommendations',), type='primary')
    b.button('Open room simulation', on_click=go_to, args=('Room simulation',))
    energy, comfort, occupancy = st.tabs(['Energy', 'Temperature and humidity', 'Occupancy'])
    with energy:
        chart(day, [('energy_kwh', 'Fixed schedule', BLUE, 'solid', 'linear'),
                    ('scenario_kwh', 'Occupancy-aware', TEAL, 'dash', 'linear')],
              'Cooling energy (kWh per 15 min)', cursor=cursor)
        model = forecast_model()
        result = model.at(room_id, cursor)
        if result.empty:
            st.info('Forecast is shown only for held-out dates with a complete next-hour window.')
        else:
            forecast = result.iloc[0]
            st.metric('Next-hour cooling forecast · fixed schedule',
                      amount(forecast.forecast, '.2f', ' kWh'))
            st.caption(f'{model.name} · Four intervals after {cursor:%H:%M}, through {forecast.target_end:%H:%M}')
    with comfort:
        chart(day, [('temperature_c', 'Fixed schedule', BLUE, 'solid', 'linear'),
                    ('scenario_temp_c', 'Occupancy-aware', TEAL, 'dash', 'linear')],
              'Indoor temperature (°C)', band=True, cursor=cursor)
        chart(day, [('humidity_pct', 'Fixed schedule RH', AMBER, 'solid', 'linear')],
              'Relative humidity (%)', cursor=cursor)
    with occupancy:
        chart(day, [('occupancy_persons', 'People present', TEAL, 'solid', 'hv')],
              'Occupancy (people)', cursor=cursor)
        booked = day[day.booked == 1]
        st.caption(f'{len(booked)} booked 15-minute slots on the selected day.')
    with st.expander('Joined records and CSV'):
        exported = day.assign(data_source='simulated')
        st.dataframe(exported, width='stretch', hide_index=True)
        st.download_button('Download selected room and day', exported.to_csv(index=False),
                           file_name=f'{room_id}_{cursor:%Y-%m-%d}.csv', mime='text/csv')


def recommendations(current, day, cursor, room_id):
    st.subheader(f'Recommendations · {current["name"]}')
    future = records(cursor + pd.Timedelta(minutes=15), cursor + pd.Timedelta(minutes=75), room_id)
    action, reason = advise(current, future)
    base, scenario, saving, old, new = compare_day(day)
    with st.container(border=True):
        st.markdown(f'### {action}')
        st.write(reason)
        st.caption('Advisory only · Facilities staff review any change.')
    if old is not None and new is not None and new < old:
        st.warning('The simulated policy reduced occupied time within the demo band. '
                   'Review comfort before considering the policy.')
    a, b, c = st.columns(3)
    a.metric('Fixed schedule', amount(base, '.2f', ' kWh'))
    b.metric('Occupancy-aware policy', amount(scenario, '.2f', ' kWh'))
    c.metric('Cooling energy change', amount(-saving if saving is not None else None, '+.1f', '%'))
    if old is None or new is None:
        st.caption('Occupied comfort comparison unavailable for this day.')
    else:
        st.caption(f'Occupied intervals within 23–26 °C · Fixed {old:.1f}% · Occupancy-aware {new:.1f}%')
    st.caption('Daily comparison uses identical simulated weather and headcounts for both policies. '
               'The temperature band is a screening proxy.')
    chart(day, [('energy_kwh', 'Fixed schedule', BLUE, 'solid', 'linear'),
                ('scenario_kwh', 'Occupancy-aware', TEAL, 'dash', 'linear')],
          'Cooling energy (kWh per 15 min)', cursor=cursor)
    with st.expander('Decision history'):
        history = day.loc[day.timestamp <= cursor, ['timestamp', 'booked', 'occupancy_persons', 'decision']]
        st.dataframe(history.tail(12).iloc[::-1], width='stretch', hide_index=True)
    with st.expander('Forecast evaluation'):
        model = forecast_model()
        st.write('Validation MAE (kWh)', model.validation_mae)
        st.dataframe(pd.DataFrame(model.metrics).T.round(3), width='stretch')
        st.caption(f'Test starts {TEST:%d %b %Y}. MAPE uses {model.positive_targets:,} positive targets. '
                   'Forecast errors describe simulated energy only.')


def room_simulation(current, cursor):
    st.subheader(f'Room simulation · {current["name"]}')
    st.caption('What-if simulation for the next hour · The room history stays fixed.')
    key, settings = scenario_settings(current)
    with st.container(border=True):
        left, right = st.columns(2)
        with left:
            setpoint_buttons(current['name'], key, settings['setpoint'])
            widget = 'setpoint_' + key
            st.session_state[widget] = settings['setpoint']
            st.slider('Temperature setpoint (°C)', min_value=SETPOINT_MIN, max_value=SETPOINT_MAX,
                      step=SETPOINT_STEP, key=widget, on_change=update_setting,
                      args=(key, 'setpoint', widget))
            occupancy_slider(current, key, settings)
        with right:
            for label, field in [('Simulated AC power', 'ac_power'),
                                 ('Automatic control', 'automatic')]:
                widget = field + '_' + key
                st.session_state[widget] = settings[field]
                st.toggle(label, key=widget, on_change=update_setting, args=(key, field, widget))
            st.caption('Automatic control uses occupancy and bookings. Turning AC power off overrides it.')

    try:
        steps = scenario_steps(current, settings)
    except ValueError as error:
        st.info(str(error))
        return

    first, last = steps.iloc[0], steps.iloc[-1]
    a, b, c, d = st.columns(4)
    a.metric('Temperature after one hour', amount(last.scenario_temp_c, '.1f', ' °C'),
             help=f'Starts at {current.temperature_c:.1f} °C.')
    b.metric('Cooling power · first interval', amount(first.scenario_kw, '.2f', ' kW'))
    c.metric('Scenario energy · next hour', amount(steps.scenario_kwh.sum(), '.2f', ' kWh'))
    d.metric('Fixed schedule · next hour', amount(steps.reference_kwh.sum(), '.2f', ' kWh'))
    st.caption('Both runs use the same starting temperature, weather and headcount. '
               'The fixed schedule uses a 24 °C setpoint.')

    initial = pd.DataFrame([{'timestamp': cursor, 'reference_temp_c': current.temperature_c,
                             'scenario_temp_c': current.temperature_c}])
    temperatures = pd.concat([initial, steps[initial.columns]], ignore_index=True)
    power = steps[['timestamp', 'reference_kw', 'scenario_kw']].copy()
    power['timestamp'] -= pd.Timedelta(minutes=15)
    power.loc[len(power)] = last[['timestamp', 'reference_kw', 'scenario_kw']]

    temperature, energy = st.tabs(['Indoor temperature', 'Cooling power'])
    with temperature:
        chart(temperatures, [('reference_temp_c', 'Fixed schedule', BLUE, 'solid', 'linear'),
                      ('scenario_temp_c', 'Selected controls', TEAL, 'dash', 'linear')],
              'Indoor temperature (°C)', band=True)
    with energy:
        chart(power, [('reference_kw', 'Fixed schedule', BLUE, 'solid', 'hv'),
                      ('scenario_kw', 'Selected controls', TEAL, 'dash', 'hv')],
              'Cooling power (kW)')
    st.markdown('**Simulated decision log**')
    log = pd.DataFrame({
        'Interval ending (Kuwait)': steps.timestamp.dt.strftime('%d %b %H:%M'),
        'AC enabled': steps.cooling_enabled.map({True: 'Yes', False: 'No'}),
        'Decision': steps.decision,
        'Power (kW)': steps.scenario_kw.round(2),
        'Energy (kWh)': steps.scenario_kwh.round(3),
    })
    st.dataframe(log, width='stretch', hide_index=True)


def main():
    st.session_state.setdefault('screen', 'Room overview')
    st.session_state.setdefault('room', 'R01')
    st.title('Campus Energy & Comfort')
    st.caption('AUM · Digital twin prototype · Simulated data · Kuwait time')
    with st.sidebar:
        st.header('Explore the campus')
        page = st.radio('Screen', ['Room overview', 'Room detail', 'Recommendations', 'Room simulation'],
                        key='screen')
        room_id = st.selectbox('Room', ['R01', 'R02', 'R03'], key='room',
                               format_func={'R01': 'Room A · R01', 'R02': 'Room B · R02',
                                            'R03': 'Lab A · R03'}.get)
        date = st.date_input('Date', value=TEST.date() + pd.Timedelta(days=2), min_value=START.date(),
                             max_value=(END - pd.Timedelta(days=1)).date(), format='DD/MM/YYYY')
        slots = pd.date_range(local_time(date), periods=96, freq='15min')
        slot = st.select_slider('Time in Kuwait', list(range(96)), value=45,
                                format_func=lambda i: slots[i].strftime('%H:%M'))
    cursor = slots[slot]
    st.caption(f'{cursor:%A, %d %b %Y · %H:%M} AST')
    day = records(slots[0], slots[0] + pd.Timedelta(days=1), None if page == 'Room overview' else room_id)
    snapshot = day.loc[day.timestamp == cursor]
    if snapshot.empty:
        st.warning('No telemetry is available at this time.')
        return
    if page == 'Room overview':
        overview(snapshot, day)
    elif page == 'Room detail':
        detail(snapshot.iloc[0], day, cursor, room_id)
    elif page == 'Recommendations':
        recommendations(snapshot.iloc[0], day, cursor, room_id)
    else:
        room_simulation(snapshot.iloc[0], cursor)


if __name__ == '__main__':
    main()
