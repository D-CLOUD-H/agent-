import subprocess
import sys
import time
import os

os.chdir(r"D:\miaomiaotool\SuperMew-main")

print("Starting backend server...")
print("Current directory:", os.getcwd())

# Start the backend server
process = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    cwd=r"D:\miaomiaotool\SuperMew-main"
)

print(f"Backend started with PID: {process.pid}")

# Wait and capture output for 30 seconds
start_time = time.time()
while time.time() - start_time < 30:
    line = process.stdout.readline()
    if line:
        print(line.rstrip())
    if process.poll() is not None:
        print(f"Process exited with code: {process.returncode}")
        break
    time.sleep(0.1)

# If still running after 30 seconds, detach and exit
if process.poll() is None:
    print("Backend is still running. Detaching...")
    process.terminate()
    # Give it a moment to terminate
    time.sleep(0.5)
    if process.poll() is None:
        process.kill()
    
    # Start a truly detached process
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"],
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        cwd=r"D:\miaomiaotool\SuperMew-main"
    )
    print("Backend started in detached mode")
