import os

ROOT = "/qemu"
converted = 0
linked = 0
for root, dirs, files in os.walk(ROOT):
    if ".git" in dirs:
        dirs.remove(".git")
    for name in files:
        p = os.path.join(root, name)
        try:
            with open(p, "rb") as f:
                data = f.read()
        except OSError:
            continue
        if b"\0" in data:
            continue
        if b"\r\n" in data:
            data = data.replace(b"\r\n", b"\n")
            with open(p, "wb") as f:
                f.write(data)
            converted += 1
        # Git on Windows checks out symlinks as small text files.
        if len(data) <= 200:
            text = data.decode("utf-8", "ignore").strip()
            if text.startswith("../") and "\n" not in text:
                target = os.path.normpath(os.path.join(root, text))
                if os.path.exists(target):
                    os.remove(p)
                    os.symlink(text, p)
                    linked += 1
print(f"converted {converted} files, restored {linked} symlinks")
