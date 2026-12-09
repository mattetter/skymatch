from flask import Flask, render_template, jsonify
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from metpy.plots import SkewT
from metpy.units import units
import metpy.calc as mpcalc
from io import BytesIO
import base64
from scipy.interpolate import interp1d
from siphon.catalog import TDSCatalog
import warnings
import os

app = Flask(__name__)

# How much each variable counts toward the similarity score
WEIGHTS = {
    'temperature': 1.5,
    'dewpoint': 1.0,
    'u_wind': 0.8,
    'v_wind': 0.8
}

# Pressure levels to compare on (hPa). Anything below ground on a given day
# gets dropped, so in practice Denver comparisons start around 825 or 800.
STANDARD_LEVELS = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650, 600, 550, 500, 450, 400]

# Denver is 1609 m (5,280 ft). ERA5 and GFS still report levels like 1000 hPa
# here, but those are extrapolated underground and shouldn't be compared.
GROUND_ELEVATION_M = 1609

# The historical ERA5 soundings are all from 12:00 UTC (5 or 6 AM in Denver),
# so the forecast is pulled for 12:00 UTC too. Comparing a morning sounding
# to an afternoon one would mostly measure the daily heating cycle.
SOUNDING_HOUR_UTC = 12

# Load data on startup
data_dir = os.path.dirname(os.path.abspath(__file__))
soundings = pd.read_csv(os.path.join(data_dir, 'all_soundings_2024.csv'))
soundings['date'] = pd.to_datetime(soundings['date'])
flights = pd.read_csv(os.path.join(data_dir, 'xcontest_data.csv'))
flights['date'] = pd.to_datetime(flights['date'])

# Global variable for current forecast
current_forecast = None


def fetch_current_forecast():
    """Fetch the GFS forecast for Denver at the next 12:00 UTC and convert it
    to the same format as the historical soundings."""
    latitude = 39.74
    longitude = -104.99

    # Next 12:00 UTC: this morning if it hasn't happened yet, otherwise tomorrow
    now = datetime.now(timezone.utc)
    valid_time = now.replace(hour=SOUNDING_HOUR_UTC, minute=0, second=0, microsecond=0)
    if valid_time < now:
        valid_time += timedelta(days=1)
    print(f"Fetching GFS forecast for {valid_time:%Y-%m-%d %H:%M} UTC...")

    try:
        catalog_url = 'https://thredds.ucar.edu/thredds/catalog/grib/NCEP/GFS/Global_0p25deg/latest.xml'
        catalog = TDSCatalog(catalog_url)
        latest_ds = list(catalog.datasets.values())[0]
        ncss = latest_ds.subset()
        
        query = ncss.query()
        query.lonlat_point(longitude, latitude).time(valid_time).accept('csv')
        query.variables('Geopotential_height_isobaric',
                        'Temperature_isobaric',
                        'Relative_humidity_isobaric',
                        'u-component_of_wind_isobaric',
                        'v-component_of_wind_isobaric')
        
        data = ncss.get_data(query)
        df = pd.DataFrame(data)
        
        df = df.rename(columns={
            'alt': 'pressure_Pa',
            'Geopotential_height_isobaric': 'height_m',
            'Temperature_isobaric': 'temperature_K',
            'Relative_humidity_isobaric': 'relative_humidity_%',
            'ucomponent_of_wind_isobaric': 'u_wind_ms',
            'vcomponent_of_wind_isobaric': 'v_wind_ms'
        })
        
        pressure_pa = df['pressure_Pa'].values * units.pascal
        temperature_k = df['temperature_K'].values * units.kelvin
        relative_humidity = df['relative_humidity_%'].values * units.percent
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dewpoint_k = mpcalc.dewpoint_from_relative_humidity(temperature_k, relative_humidity)
        
        df['dewpoint_K'] = dewpoint_k.to('kelvin').magnitude
        
        df_converted = pd.DataFrame({
            'date': pd.Timestamp(valid_time).tz_convert(None),
            'pressure': df['pressure_Pa'] / 100,
            'height': df['height_m'],
            'temperature': df['temperature_K'] - 273.15,
            'dewpoint': df['dewpoint_K'] - 273.15,
            'u_wind': df['u_wind_ms'],
            'v_wind': df['v_wind_ms']
        })
        
        df_converted = df_converted.sort_values('pressure', ascending=False).reset_index(drop=True)
        df_converted = df_converted[
            (df_converted['pressure'] <= 1000) & 
            (df_converted['pressure'] >= 400)
        ].reset_index(drop=True)
        
        print(f"Got {len(df_converted)} forecast levels")
        return df_converted
        
    except Exception as e:
        print(f"Error fetching forecast: {e}")
        return None


def above_ground(data):
    """Drop levels that are below Denver's ground elevation"""
    return data[data['height'] >= GROUND_ELEVATION_M]


def interpolate_to_standard_levels(data, levels=STANDARD_LEVELS):
    """Interpolate sounding data onto standard pressure levels.
    Levels outside the data's range (e.g. underground) come back as NaN
    instead of being extrapolated."""
    data = above_ground(data)
    result = {'pressure': levels}

    for var in ['temperature', 'dewpoint', 'u_wind', 'v_wind']:
        valid = ~np.isnan(data[var].values)
        if valid.sum() < 2:
            return None
        p_valid = data['pressure'].values[valid]
        var_valid = data[var].values[valid]
        f = interp1d(p_valid, var_valid, kind='linear',
                     bounds_error=False, fill_value=np.nan)
        result[var] = f(levels)
    
    return pd.DataFrame(result)


def calculate_similarity(date1, date2, is_forecast1=False, is_forecast2=False):
    """Compare weather between two days, return distance score"""
    if is_forecast1:
        day1 = current_forecast.copy()
    else:
        day1 = soundings[soundings['date'].dt.date == pd.Timestamp(date1).date()].copy()
    
    if is_forecast2:
        day2 = current_forecast.copy()
    else:
        day2 = soundings[soundings['date'].dt.date == pd.Timestamp(date2).date()].copy()
    
    if day1 is None or day2 is None or len(day1) == 0 or len(day2) == 0:
        return float('inf')
    
    day1_std = interpolate_to_standard_levels(day1)
    day2_std = interpolate_to_standard_levels(day2)

    if day1_std is None or day2_std is None:
        return float('inf')

    # Weighted RMS difference, using only levels that are above ground on both days
    total_distance = 0
    for var, weight in WEIGHTS.items():
        diff = day1_std[var].values - day2_std[var].values
        diff = diff[~np.isnan(diff)]
        if len(diff) < 3:
            return float('inf')
        total_distance += np.sqrt(np.mean(diff**2)) * weight

    return total_distance


def find_similar_days(target_date, n_matches=10, is_forecast=False):
    """Find historical days similar to target date"""
    if not is_forecast:
        target_date = pd.Timestamp(target_date)
    
    all_dates = soundings['date'].dt.date.unique()
    
    if not is_forecast:
        all_dates = [d for d in all_dates if d != target_date.date()]
    
    similarities = []
    for date in all_dates:
        score = calculate_similarity(
            target_date if not is_forecast else None, 
            date,
            is_forecast1=is_forecast, 
            is_forecast2=False
        )
        if not np.isinf(score):
            similarities.append((date, score))
    
    similarities.sort(key=lambda x: x[1])
    return similarities[:n_matches]


def get_flight_data(match_date):
    """Helper to get flight data for a date"""
    flight_data = flights[flights['date'].dt.date == match_date]
    if len(flight_data) > 0 and flight_data['flights'].values[0] >= 0:
        return int(flight_data['flights'].values[0]), float(flight_data['max_distance'].values[0])
    return 0, 0


def get_sounding_data(match_date):
    """Helper to get sampled sounding data for sparklines"""
    match_sounding = soundings[soundings['date'].dt.date == match_date]
    if len(match_sounding) > 0:
        sampled = match_sounding.iloc[::3]
        return {
            'pressure': sampled['pressure'].tolist(),
            'temperature': sampled['temperature'].tolist(),
            'dewpoint': sampled['dewpoint'].tolist()
        }
    return None


def build_match_result(matches):
    """Build result list from matches"""
    result = []
    for match_date, score in matches:
        num_pilots, max_distance = get_flight_data(match_date)
        sounding_data = get_sounding_data(match_date)
        result.append({
            'date': str(match_date),
            'score': float(score),
            'num_pilots': num_pilots,
            'max_distance': max_distance,
            'sounding': sounding_data
        })
    return result


def plot_sounding(fig, position, data, title):
    """Draw one Skew-T panel (temperature, dewpoint, wind barbs)"""
    data = above_ground(data)
    p = data['pressure'].values * units.hPa
    T = data['temperature'].values * units.degC
    Td = data['dewpoint'].values * units.degC
    u = data['u_wind'].values * units('m/s')
    v = data['v_wind'].values * units('m/s')

    skew = SkewT(fig=fig, subplot=(1, 2, position), aspect=150)
    skew.plot(p, T, 'r', linewidth=2, label='Temperature')
    skew.plot(p, Td, 'g', linewidth=2, label='Dewpoint')
    skew.plot_barbs(p[::2], u[::2], v[::2])
    skew.ax.set_ylim(850, 400)
    skew.ax.set_xlim(-30, 40)
    skew.ax.set_xlabel('Temperature (°C)')
    skew.ax.set_ylabel('Pressure (hPa)')
    skew.ax.legend(loc='upper left')
    skew.ax.set_title(title, fontsize=12, fontweight='bold')

    # Rough altitudes (MSL) so pilots don't have to think in hPa
    for p_level, label in [(700, '10,000 ft'), (600, '14,000 ft'), (500, '18,000 ft')]:
        skew.ax.text(1.02, p_level, label, fontsize=8, va='center', ha='left',
                     color='darkgray', transform=skew.ax.get_yaxis_transform())
    return skew


def create_comparison_plot(target_date, match_date, is_forecast=False):
    """Create side-by-side Skew-T comparison plot, returned as base64 PNG"""
    if is_forecast:
        target_data = current_forecast.copy()
        target_label = f"Forecast: {target_data['date'].iloc[0]:%Y-%m-%d} 12Z"
    else:
        target_data = soundings[soundings['date'].dt.date == pd.Timestamp(target_date).date()].copy()
        target_label = f'Target: {target_date}'

    match_data = soundings[soundings['date'].dt.date == pd.Timestamp(match_date).date()].copy()

    if target_data is None or len(target_data) == 0 or len(match_data) == 0:
        return None

    similarity = calculate_similarity(target_date, match_date, is_forecast1=is_forecast, is_forecast2=False)

    fig = plt.figure(figsize=(14, 6))
    plot_sounding(fig, 1, target_data, target_label)
    right = plot_sounding(fig, 2, match_data, f'Match: {match_date} (score {similarity:.1f})')
    right.ax.set_yticklabels([])
    right.ax.set_ylabel('')
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# Routes

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/dates')
def get_dates():
    """Return list of available dates"""
    dates = sorted(soundings['date'].dt.date.unique())
    return jsonify([str(d) for d in dates])


@app.route('/api/matches/<date>')
def get_matches(date):
    """Get similar days for a given date"""
    matches = find_similar_days(date, n_matches=10)
    return jsonify(build_match_result(matches))


@app.route('/api/forecast_matches')
def get_forecast_matches():
    """Get similar historical days for current forecast"""
    global current_forecast
    
    if current_forecast is None:
        current_forecast = fetch_current_forecast()
        if current_forecast is None:
            return jsonify({'error': 'Could not fetch forecast'}), 500
    
    matches = find_similar_days(None, n_matches=10, is_forecast=True)
    return jsonify(build_match_result(matches))


@app.route('/api/fetch_forecast')
def api_fetch_forecast():
    """Fetch current forecast from NOAA"""
    global current_forecast
    current_forecast = fetch_current_forecast()
    
    if current_forecast is None:
        return jsonify({'success': False, 'error': 'Could not fetch forecast'}), 500
    
    return jsonify({'success': True, 'message': f'Fetched {len(current_forecast)} levels'})


@app.route('/api/comparison/<target_date>/<match_date>')
def get_comparison(target_date, match_date):
    """Generate comparison plot"""
    is_forecast = target_date == 'forecast'
    img = create_comparison_plot(target_date, match_date, is_forecast=is_forecast)
    
    if img is None:
        return jsonify({'error': 'Could not generate plot'}), 400
    
    return jsonify({'image': img})


@app.route('/api/scatter_data')
def get_scatter_data():
    """Get all flight data for scatter plot"""
    data = []
    for _, row in flights.iterrows():
        if row['flights'] >= 0 and row['max_distance'] >= 0:
            data.append({
                'date': str(row['date'].date()),
                'num_pilots': int(row['flights']),
                'max_distance': float(row['max_distance'])
            })
    return jsonify(data)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
