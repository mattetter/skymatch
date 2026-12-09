# SkyMatch

A small Flask app for paragliding around Denver. It takes the GFS forecast
sounding for Denver, finds the days in 2024 whose atmosphere looked most
similar, and shows how many people flew on those days and how far they got
(from XContest).

The idea is that a forecast is easier to judge if you can say "this looks
like August 20th, and 13 flights went up that day."

## How it works

1. Forecast: `fetch_current_forecast()` uses Siphon to pull a single
   point (39.74, -104.99) from the latest GFS 0.25° run on Unidata's THREDDS
   server: height, temperature, relative humidity and u/v wind on pressure
   levels. MetPy converts RH to dewpoint.
2. History: `all_soundings_2024.csv` has ERA5 reanalysis profiles for the
   same point, one per day at 12:00 UTC. `xcontest_data.csv` has the number of
   flights launched within 50 km of Denver each day and the longest distance.
3. Matching: Both soundings are interpolated onto the same pressure levels
   (1000 to 400 hPa). Levels below Denver's ground elevation (1609 m) are
   dropped. The score is an RMS difference for temperature, dewpoint, u wind
   and v wind, weighted and summed. Lower means more similar.
4. Display: The ten closest days show up as small sounding thumbnails.
   Clicking one draws both Skew-Ts side by side, and a scatter plot shows
   where that day sits among the other flying days that month.

## Running it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000.

Or with Docker (serves on localhost:8085):

```bash
docker compose up -d --build
```

## Known limitations

- Time of day: The historical soundings are from 12:00 UTC, which is
  early morning in Denver, so the forecast is pulled for the next 12:00 UTC
  to match. That compares morning to morning, but thermals happen in the
  afternoon. An afternoon comparison would need a new ERA5 download.
- One year of history: 366 days isn't many to match against, especially
  for unusual weather.
- Hand-picked weights: Temperature counts the most, then dewpoint, then
  wind. I chose these by feel. They could be fit against the flight data.
- Flights measure more than weather: Weekends and holidays get more
  pilots regardless of conditions.
- No surface data: The comparison starts around 825 hPa, so it misses
  what's happening in the lowest few hundred meters.

## Fixed

- Earlier versions compared all levels from 1000 hPa up. In Denver, 1000 to
  850 hPa is always underground, and those values were extrapolated, so about
  half the score was based on air that doesn't exist.
- Earlier versions didn't ask GFS for a specific time, so the forecast
  wasn't necessarily for 12:00 UTC like the history.

## Data sources

- GFS forecasts via [Unidata THREDDS](https://thredds.ucar.edu)
- [ERA5 reanalysis](https://cds.climate.copernicus.eu/) from Copernicus
- Flight logs from [XContest](https://www.xcontest.org)
