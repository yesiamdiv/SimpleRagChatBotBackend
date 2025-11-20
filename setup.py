from pathlib import Path
import subprocess
import sys
import shutil
import platform

ENV_EXAMPLE = """# Backend environment example
# OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-api-key-here

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434

# Application Configuration
HOST=0.0.0.0
PORT=8000
"""

# OPTIONAL: If you want to force Python 3.11, set this
PREFERRED_PYTHON = None   # Example: r"C:\Path\To\Python311\python.exe"


# --------------------------------------------------------------------------- #
# Utility Functions
# --------------------------------------------------------------------------- #

def run_subprocess(cmd, cwd=None):
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=cwd)


def ensure_data_dir():
    p = Path('data')
    p.mkdir(exist_ok=True)
    return p


def write_env_example(path=Path('.env.example')):
    path.write_text(ENV_EXAMPLE)
    print(f"Wrote {path}")


def copy_to_env(src=Path('.env.example'), dst=Path('.env')):
    if not dst.exists():
        shutil.copy(src, dst)
        print(f"Copied {src} -> {dst}")
    else:
        print(f"{dst} already exists — leaving it unchanged.")


# --------------------------------------------------------------------------- #
# Virtual Environment Handling
# --------------------------------------------------------------------------- #

def create_venv(venv_dir='venv'):
    venv_path = Path(venv_dir)
    if venv_path.exists():
        print(f"Virtualenv '{venv_dir}' already exists.")
        return venv_path

    if PREFERRED_PYTHON:
        python_exec = PREFERRED_PYTHON
        print(f"Creating venv using preferred Python: {python_exec}")
    else:
        python_exec = sys.executable
        print(f"Creating venv using system Python: {python_exec}")

    run_subprocess([python_exec, '-m', 'venv', venv_dir])
    return venv_path


def get_venv_python(venv_dir='venv'):
    if platform.system() == 'Windows':
        return str(Path(venv_dir) / 'Scripts' / 'python.exe')
    return str(Path(venv_dir) / 'bin' / 'python')


# --------------------------------------------------------------------------- #
# Requirements Installation
# --------------------------------------------------------------------------- #

def install_requirements(venv_dir='venv', req_file='requirements.txt'):
    req_path = Path(req_file)
    if not req_path.exists():
        print(f"{req_file} not found — skipping installation.")
        return

    venv_python = get_venv_python(venv_dir)

    # Safety upgrade
    run_subprocess([venv_python, "-m", "pip", "install", "--upgrade", "pip"])

    print("\nInstalling dependencies...\n")
    try:
        run_subprocess([venv_python, "-m", "pip", "install", "-r", req_file])
        print("Dependencies installed successfully.\n")
    except subprocess.CalledProcessError as e:
        print("\n❌ Failed to install some dependencies.")
        print("This is usually caused by incompatible versions.")
        raise e


# --------------------------------------------------------------------------- #
# Running Main Application
# --------------------------------------------------------------------------- #

def run_main(venv_dir='venv', main_file='main.py'):
    main_path = Path(main_file)
    if not main_path.exists():
        print(f"{main_file} not found — skipping execution.")
        return

    venv_python = get_venv_python(venv_dir)
    print(f"Launching backend using {venv_python}...\n")

    subprocess.run([venv_python, str(main_path)], check=False)


# --------------------------------------------------------------------------- #
# Entry Point
# --------------------------------------------------------------------------- #

def main():
    print("=== Initializing Project Setup ===\n")

    ensure_data_dir()
    write_env_example()
    copy_to_env()

    venv_dir = 'venv'

    try:
        create_venv(venv_dir)
        install_requirements(venv_dir)
    except subprocess.CalledProcessError:
        print("\n❌ Setup failed due to installation errors.\n")
        return

    print("✔ Setup complete.\n")
    run_main(venv_dir)


if __name__ == "__main__":
    main()



