"""Train, compile and check the font in one go:  python make.py  (or --quick for a rough trial of a minute or two).
Extra arguments go to train.py."""
import subprocess, sys
quick = "--quick" in sys.argv
extra = [a for a in sys.argv[1:] if a != "--quick"]
run = lambda *a: subprocess.run([sys.executable, *a], check=True)
run("train.py", "--out", "out/model.npz", *(["--n", "8000", "--iters", "1000", "--k", "128", "--rows", "256"] if quick else []), *extra)
run("compile.py", "out/NekoMotion")
run("verify.py", "10", "4")
run("page.py")
print("Done. Open neko-motion.html")
