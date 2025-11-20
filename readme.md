
# 🚀 1. First-Time Setup

Make sure you have **Python 3.10 or newer** installed.

Then run:

### **Windows**

```
python setup.py
```

### **macOS / Linux**

```
python3 setup.py
```

The script will:

1. Create a folder named `venv/`
2. Install all Python dependencies
3. Create `data/` if missing
4. Generate `.env.example`
5. Copy `.env.example → .env` (if no `.env` exists)
6. Launch the backend (`main.py`)

After setup completes, the backend will automatically start.

---

# ⚙️ 2. Configuration

The `.env` file is created automatically on first setup.

You can edit it to change:

* `OPENAI_API_KEY`
* `OLLAMA_BASE_URL`
* `HOST` / `PORT`
* other environment variables

---

# 🏃 3. Running the Project Later (Manual Activation)

After the first setup, you do **not** run `setup.py` again.
You only activate the virtual environment and run the backend.

---

## ✔ Windows

### **Activate the virtual environment:**

```
venv\Scripts\activate
```

### **Run the backend:**

```
python main.py
```

---

## ✔ macOS / Linux

### **Activate the virtual environment:**

```
source venv/bin/activate
```

### **Run the backend:**

```
python main.py
```

---

# 🛑 4. Deactivating the Virtual Environment

To exit the virtual environment:

```
deactivate
```

---

# 🔄 5. Reinstalling Dependencies (Optional)

If you update `requirements.txt`, reinstall inside the venv:

### Windows:

```
venv\Scripts\python -m pip install -r requirements.txt
```

### macOS / Linux:

```
venv/bin/python -m pip install -r requirements.txt
```

---

# 🧹 6. Resetting the Environment (Optional)

If you want to completely reset the project:

1. Delete the `venv/` folder
2. Run setup again:

```
python setup.py
```

---
