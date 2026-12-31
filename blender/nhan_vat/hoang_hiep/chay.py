"""Chay mot script trong Blender, toi da 3 Blender cung luc de khong day may:  python chay.py bo_phan/chan.py [tham so]"""
import subprocess, sys, os, time, tempfile, ctypes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")          # ma tran nho: nhieu luong chi tranh nhau may
BL = r"D:\Blender Foundation\Blender 5.2\blender.exe"; HERE = os.path.dirname(os.path.abspath(__file__)); L = os.path.join(tempfile.gettempdir(), "boss_blender_%d.khoa")


def song(pid):
    """False chi khi tasklist tra loi ro la khong con tien trinh (may ban co the tra ve rong)."""
    r = subprocess.run(["tasklist", "/NH", "/FO", "CSV", "/FI", "PID eq %s" % pid], capture_output=True, text=True).stdout
    return '"%s"' % pid in r or not r.strip()


def ram():
    """GB RAM con trong."""
    class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("l", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in "abcdefg"]
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.b / 2 ** 30


k = None
while k is None:
    for i in range(3):
        p = L % i
        try:
            if i and ram() < 2.5: continue        # may sap het RAM: chi chay mot Blender
            f = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(f, str(os.getpid()).encode()); os.close(f); k = p; break
        except FileExistsError:
            try:
                pid = open(p).read().strip()
                if pid and not song(pid): os.remove(p)
            except OSError: pass
    else: time.sleep(1.5)
try:
    r = subprocess.run([BL, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", "import sys, runpy; sys.dont_write_bytecode = True; sys.path.insert(0, %r); runpy.run_path(%r, run_name='__main__')" % (HERE, os.path.join(HERE, sys.argv[1])), "--", *sys.argv[2:]], capture_output=True, text=True, encoding="utf8", errors="replace")
    bo = ("Blender 5", "Fra:", "Saved:", "Time:", "Read prefs", "Info: Baking", "Blender quit"); print("\n".join(x for x in (r.stdout + r.stderr).splitlines() if x.strip() and not x.startswith(bo))[-6000:]); sys.exit(r.returncode)
finally:
    try: os.remove(k)
    except OSError: pass
