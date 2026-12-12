# Data

`data/raw/` is **not committed** to this repository. This file explains where the data comes from, under which terms, and how to fetch it.

## Match and ranking data: Jeff Sackmann / Tennis Abstract

> Tennis databases, files, and algorithms by [Jeff Sackmann / Tennis Abstract](http://www.tennisabstract.com/), licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). Based on a work at <https://github.com/JeffSackmann>.

Original repository: <https://github.com/JeffSackmann/tennis_atp>

**License terms (CC BY-NC-SA 4.0)**
- **Attribution:** credit Jeff Sackmann, link to the original source, and state any changes made.
- **NonCommercial:** no commercial use. This project is university coursework.
- **ShareAlike:** data derived from these files (for example the tables in `data/processed/`) is shared under the same license.

**Changes made:** the files in `data/raw/` are unmodified. This project filters them by season and aggregates match results into ranking points per player and tournament.

**Where our copy comes from:** the files were taken from an unofficial archival mirror, [Aneeshers/tennis-sackmann-archive](https://github.com/Aneeshers/tennis-sackmann-archive), at commit `83733587353df8a41f2fd4f516147d5aa83f5a8d` (downloaded 11 November 2026, the qualifying files on 3 December 2026). The original `tennis_atp` repository returned HTTP 404 when checked on 2 December 2026. The mirror redistributes the data under the same license. The license statement above is quoted from Sackmann's own README, preserved in the mirror as `atp/UPSTREAM_README.md`; it could not be checked against the original repository.

### Files used

| File | Used for |
|---|---|
| `atp_matches_2022.csv` – `2024.csv` | expected points, field strength, entry cut-offs |
| `atp_matches_2025.csv` | evaluation, and a test that checks the typed calendar; never read when planning |
| `atp_matches_qual_chall_2022.csv` – `2025.csv` | tour-level qualifying results (2022–2024 planning, 2025 evaluation); Challenger rows are ignored |
| `atp_rankings_20s.csv` | player ranking at the start of a season |
| `atp_players.csv` | player id and name |
| `matches_data_dictionary.txt` | column definitions |

### Download

Run from the repository root:

```sh
base=https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/83733587353df8a41f2fd4f516147d5aa83f5a8d
dest=data/raw/sackmann
mkdir -p $dest/atp
for f in atp_matches_2022.csv atp_matches_2023.csv atp_matches_2024.csv atp_matches_2025.csv \
         atp_matches_qual_chall_2022.csv atp_matches_qual_chall_2023.csv atp_matches_qual_chall_2024.csv \
         atp_matches_qual_chall_2025.csv atp_players.csv atp_rankings_20s.csv matches_data_dictionary.txt UPSTREAM_README.md; do
  curl -fL "$base/atp/$f" -o "$dest/atp/$f"
done
curl -fL "$base/LICENSE" -o $dest/LICENSE
curl -fL "$base/README.md" -o $dest/README.md
```

Verify: `cd data && shasum -a 256 -c SHA256SUMS`. The list also covers the three ATP documents below, which this script does not download: until you add them by hand, those three lines report `FAILED`.

### Known limitations
- `tourney_level = A` does not distinguish ATP 250 from ATP 500; 2025 categories come from the calendar, 2022–2024 ones from a list of that period's ATP 500s in `src/features/expected_points.py` (13 per season).
- Challenger main draws and ITF results are not used.
- `tourney_date` is usually the Monday of the tournament week, not the exact start date.

## ATP documents

Copyright ATP Tour, Inc. Used as a reference for rules and dates; not redistributed in this repository. Download them from atptour.com.

| File in `data/raw/` | Used for |
|---|---|
| `2025-rulebook_16jan.pdf` | ranking rule (section 9.03), points table |
| `25rulebook-changesmay202025.pdf` | 2025 amendments |
| `calendars/atp_2025_tour_calendar_25nov2024.pdf` | source of the 2025 calendar |

## Hand-made tables (`data/manual/`, committed)

| File | Content |
|---|---|
| `atp_2025_calendar.csv` | typed from ATP's 2025 calendar PDF dated 25 November 2024: week, length, city, surface, category, draw size. `key` is the tournament name used in Sackmann's files. |
| `points_2025.csv` | singles points per round, copied from the 2025 rulebook, section 9.03.G (PDF p.133); qualifying points omitted |
| `qualifying_points_2025.csv` | points for qualifying, same rulebook section |
| `cities.csv` | approximate city-centre coordinates, entered by hand; checked against the [Open-Meteo geocoding service](https://open-meteo.com/en/docs/geocoding-api) (based on [GeoNames](https://www.geonames.org), CC BY 4.0) on 3 December 2026 |
| `capitals.csv` | capital city per player country code (`ioc`), entered by hand; used as the player's home in the 2025 evaluation |

`python3 -m src.data.tournaments` builds `data/processed/tournaments.csv` from the calendar and the city table only, so it contains nothing learned during 2025. After publication Antwerp moved to Brussels and Belgrade to Athens; the plan keeps the announced cities, and evaluation must map them. Canada and Cincinnati share week 32 and players play both, so Cincinnati blocks only week 33 (`duration_weeks` stays 2).

`python3 -m src.features.expected_points` writes `data/processed/expected_points.csv` from the 2022–2024 results. It is derived from Sackmann's data and is shared under CC BY-NC-SA 4.0.

## Map outlines (`data/external/`, committed)

`ne_110m_land.geojson` is the 1:110m land layer of [Natural Earth](https://www.naturalearthdata.com), public domain, taken unmodified from [nvkelso/natural-earth-vector](https://github.com/nvkelso/natural-earth-vector) at commit `ca96624a56bd078437bca8184e78163e5039ad19`. Used only to draw route maps.

## Assumptions (not data)
- Travel and lodging costs are assumptions, not data.
