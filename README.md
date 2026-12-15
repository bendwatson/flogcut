# Flogcut by Motorflog

Flogcut is a web app that removes the background from vehicle photos, puts each vehicle on your chosen background and adds your logo. It keeps damage such as hanging bumpers and loose trim. It runs on one PC in the office, and anyone on your network can use it from a web browser.

## First-time setup (Windows)

1. Install **Python 3.11 or newer** from https://www.python.org/downloads/. On the first installer screen, tick **"Add python.exe to PATH"**.
2. Unzip this folder somewhere permanent, for example `C:\Flogcut`.
3. Double-click **`start_flogcut.bat`**.
   - The first run installs everything and downloads the AI model (about 900 MB), so it takes a few minutes.
   - When it's ready, your browser opens at http://localhost:5000.
4. Go to **Branding** and upload your Motorflog logo. A PNG with a transparent background looks best.
5. Go to **Backgrounds**, upload your own backgrounds (showroom, forecourt and so on), and click **Use this** on the one you want as the default.

After setup, double-click `start_flogcut.bat` whenever you want to use Flogcut. Keep the black window open while you work.

**Slower PC?** Run `.venv\Scripts\python download_model.py --lite` to use the smaller, faster model. The quality is slightly lower. A PC with an NVIDIA graphics card is much faster. To use it, run `.venv\Scripts\pip install onnxruntime-gpu`.

**Other PCs in the office** can open `http://<name-of-this-pc>:5000`. If they can't connect, allow port 5000 through Windows Firewall.

## Daily use

1. Click **Create Advert**. Give it a label, choose **Full Cut** or **Half Cut**, set **Crop** on or off, then drop in your photos and click **Submit**.
2. The photos are processed in the background. Open the advert to see the results.
3. Click any photo to change its settings. Changes apply straight away.
   - **Cut type:** Full Cut puts the vehicle on a new background. Half Cut keeps the real floor and shadows. If you use Half Cut, set where the real floor starts with **Floor line**.
   - **Image crop**, **Exterior/Interior** (Interior keeps the original photo and only adds your logo), **Logo position** (Top Left, Top Centre, Top Right or Hidden), **Shadow**.
   - **Vehicle size** and **Move left/right, up/down** let you adjust where the vehicle sits.
   - **Background (this photo)** or **Background for whole advert** changes the backdrop. Choose **Transparent** if you need a PNG with no background.
   - **Touch up cut-out:** if the AI clipped part of the vehicle, such as a hanging bumper, paint over it with **Restore**. Use **Erase** to remove leftover background. Ctrl+Z undoes a stroke.
   - **Apply look to all photos** copies this photo's cut, crop, logo and shadow settings to every photo in the advert.
4. Click **Download All** to get a zip of the finished photos. Choose JPG or PNG under **Settings**.

## Where things are stored

Everything is in the `data` folder: the original photos, the cut-out masks, the finished images, your backgrounds, your logo and the database (`studio.db`). Back this folder up. Delete it only if you want to start again from scratch.

## Technical notes

- Cut-outs use **BiRefNet** (MIT licence) running locally through onnxruntime. No photos leave your network and there are no per-image fees.
- Small specks are cleaned out of each mask, but separate pieces such as a detached bumper are deliberately kept.
- Settings changes re-render from the saved mask, so they are quick. Only **Re-run AI** runs the model again.
- The app is Flask (`app.py`) served by waitress (`serve.py`). The image engine is in `engine.py`.
