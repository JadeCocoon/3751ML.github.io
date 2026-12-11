# CMP3751 study pack: GitHub Pages site

Static page with one-click downloads: the whole study pack as a zip, and each file individually.

## Layout
| Path | Purpose |
|---|---|
| `index.html` | The page (single file, no build step, no external requests) |
| `.nojekyll` | Tells GitHub Pages to serve files as-is |
| `downloads/CMP3751_study_pack.zip` | Zip of everything in `study_pack/` |
| `study_pack/00_overview_START_HERE/` | Study plan, delivery plan, criteria, dataset guide |
| `study_pack/1a` to `1f/` | Topic guide, toolbox and discussion questions per subtask |
| `study_pack/2a` to `2e/` | Discussion questions per subtask |

## Launch
1. Create a new **public** repo on GitHub (Pages on private repos needs a paid plan).
2. Copy the *contents* of this folder into the repo root and push (`.nojekyll` is hidden; make sure it goes too).
3. Repo → **Settings → Pages** → Source: *Deploy from a branch* → Branch `main`, folder `/ (root)` → Save.
4. Site appears at `https://<username>.github.io/<repo>/` within a minute or two.

## Update the pack
After changing anything in `study_pack/`, rebuild the zip (PowerShell, from this folder):
```
Compress-Archive -Path study_pack\* -DestinationPath downloads\CMP3751_study_pack.zip -Force
```
The contents table and the file count/size in `index.html` are written in by hand, so edit rows there when you add, remove or rename files.
