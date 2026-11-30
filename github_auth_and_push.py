import subprocess
import re
import sys
import os
import time

GH_EXE = r"C:\Program Files\GitHub CLI\gh.exe"

print("[*] Starting GitHub CLI authentication flow...")
proc = subprocess.Popen(
    [GH_EXE, "auth", "login", "--web", "-p", "https"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1
)

# Send Enter immediately in case it prompts
time.sleep(1)
try:
    proc.stdin.write("\n")
    proc.stdin.flush()
except Exception:
    pass

code = None
start_time = time.time()

# Read stderr and stdout non-blockingly or line-by-line
import threading

output_lines = []

def reader(pipe, name):
    for line in iter(pipe.readline, ''):
        output_lines.append(line)
        print(f"[{name}] {line.strip()}", flush=True)

t_err = threading.Thread(target=reader, args=(proc.stderr, "gh-err"), daemon=True)
t_out = threading.Thread(target=reader, args=(proc.stdout, "gh-out"), daemon=True)
t_err.start()
t_out.start()

# Wait for code to appear
for _ in range(30):
    time.sleep(0.5)
    full_text = "".join(output_lines)
    m = re.search(r"([A-Z0-9]{4}-[A-Z0-9]{4})", full_text)
    if m:
        code = m.group(1)
        with open("auth_code.txt", "w") as f:
            f.write(code)
        print(f"\n=======================================================")
        print(f">>> GITHUB DEVICE ONE-TIME CODE: {code} <<<")
        print(f">>> Open https://github.com/login/device and enter: {code} <<<")
        print(f"=======================================================\n", flush=True)
        break

if not code:
    print("[!] Could not extract code. Output lines:")
    print("".join(output_lines))
    sys.exit(1)

# Now wait for the user to enter code in browser and for gh to exit
print("[*] Waiting for user authorization on GitHub (15-minute window)...", flush=True)
try:
    rc = proc.wait(timeout=900)
except subprocess.TimeoutExpired:
    print("[!] Authorization timed out after 15 minutes.", flush=True)
    proc.kill()
    sys.exit(1)

if rc != 0:
    print(f"[!] gh auth login exited with code {rc}", flush=True)
    sys.exit(rc)

print("\n[+] Successfully authenticated with GitHub!", flush=True)

# Step 2: Create repository on GitHub and push
repo_name = "Precision-Dermatology-AI-Cellular-Diet-Intelligence"
print(f"[*] Creating public repository '{repo_name}' under authenticated account...", flush=True)

res = subprocess.run(
    [GH_EXE, "repo", "create", repo_name, "--public", "--source=.", "--remote=origin", "--push"],
    capture_output=True,
    text=True
)
print("Create/Push stdout:", res.stdout)
print("Create/Push stderr:", res.stderr)

if res.returncode == 0:
    print(f"\n[+] SUCCESS! Repository created and code pushed successfully!")
    print(f"[+] Repository URL: https://github.com/AlamNawazSha/{repo_name}")
else:
    # If repo might already exist or remote was set, try git push directly
    print("[*] Trying git push -u origin main...", flush=True)
    push_res = subprocess.run(["git", "push", "-u", "origin", "main"], capture_output=True, text=True)
    print("Git push stdout:", push_res.stdout)
    print("Git push stderr:", push_res.stderr)
    if push_res.returncode == 0:
        print(f"\n[+] SUCCESS! Code pushed successfully!")
        print(f"[+] Repository URL: https://github.com/AlamNawazSha/{repo_name}")
