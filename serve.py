"""Flogcut server. Exits quietly if Flogcut is already running."""
import os, socket, sys

port = int(os.environ.get("PORT", 5000))
# wait up to ~20s for the port (an older copy may still be closing after an update)
import time as _t
for _i in range(20):
    s = socket.socket()
    try:
        s.bind(("0.0.0.0", port))
        s.close()
        break
    except OSError:
        s.close()
        _t.sleep(1)
else:
    print("Flogcut is already running.")
    sys.exit(3)

def ensure_autostart():
    """Start Flogcut automatically when this Windows user logs in."""
    if os.name != "nt" or not os.environ.get("APPDATA"):
        return
    startup = os.path.join(os.environ["APPDATA"], "Microsoft", "Windows", "Start Menu", "Programs", "Startup")
    target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flogcut_background.vbs")
    entry = os.path.join(startup, "Flogcut.vbs")
    text = f'CreateObject("WScript.Shell").Run """{target}""", 0, False\r\n'
    try:
        if not os.path.exists(entry) or open(entry).read() != text:
            os.makedirs(startup, exist_ok=True)
            with open(entry, "w", newline="") as fh:
                fh.write(text)
            print("  Auto-start at Windows login: enabled")
    except OSError as e:
        print("  Could not set up auto-start:", e)


ensure_autostart()


def watch_for_updates():
    """When Flogcut's program files change (an update), restart automatically."""
    import threading, time, glob, subprocess
    base = os.path.dirname(os.path.abspath(__file__))
    files = lambda: glob.glob(os.path.join(base, "*.py")) + glob.glob(os.path.join(base, "templates", "*.html"))
    snap = lambda: {f: os.path.getmtime(f) for f in files()}
    first = snap()

    def loop():
        while True:
            time.sleep(5)
            try:
                if snap() != first:
                    time.sleep(3)  # let the rest of the update finish copying
                    print("Update detected - restarting Flogcut", flush=True)
                    if os.name == "nt":
                        import sys as _s
                        vbs = os.path.join(base, "flogcut_background.vbs")
                        subprocess.Popen([_s.executable, "-c",
                                          "import time,subprocess;time.sleep(4);subprocess.Popen(['wscript', r'%s'])" % vbs],
                                         creationflags=0x00000008 | 0x00000200 | 0x08000000, close_fds=True)
                    os._exit(0)
            except Exception as e:
                print("watcher:", e, flush=True)
    threading.Thread(target=loop, daemon=True).start()


watch_for_updates()

from waitress import serve
from app import app
import engine

print(f"\n  Flogcut running - open http://localhost:{port}")
print(f"  Other PCs on your network: http://{socket.gethostname()}:{port}")
print(f"  AI model: {'installed' if engine.model_available() else 'NOT installed - run download_model.py'}\n", flush=True)
serve(app, host="0.0.0.0", port=port, threads=8)
