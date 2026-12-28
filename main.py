import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Initialize FastAPI App
app = FastAPI(
    title="DubSync AI",
    description="Lip-Sync Oriented Automatic Video Dubbing System with Pause Alignment",
    version="1.0.0"
)

# Base directory path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Mount static directories (CSS, JS, Images)
static_dir = os.path.join(BASE_DIR, "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Configure Jinja2 Template Directory
templates_dir = os.path.join(BASE_DIR, "templates")
if not os.path.exists(templates_dir):
    os.makedirs(templates_dir)

templates = Jinja2Templates(directory=templates_dir)

# --- Frontend Routes ---

@app.get("/", response_class=HTMLResponse)
@app.get("/home", response_class=HTMLResponse)
async def get_home(request: Request):
    """
    Renders the Home page of DubSync AI containing Hero, Features, and Call-To-Action.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/upload", response_class=HTMLResponse)
async def get_upload(request: Request):
    """
    Renders the interactive SyncStudio Workspace.
    """
    return templates.TemplateResponse("upload.html", {"request": request})

@app.get("/history", response_class=HTMLResponse)
async def get_history(request: Request):
    """
    Renders the history records of precompiled dubbing jobs.
    """
    return templates.TemplateResponse("history.html", {"request": request})

@app.get("/about", response_class=HTMLResponse)
async def get_about(request: Request):
    """
    Renders the detailed project information and core technology stack badges.
    """
    return templates.TemplateResponse("about.html", {"request": request})

@app.get("/login", response_class=HTMLResponse)
async def get_login(request: Request):
    """
    Renders the login/signup page.
    """
    return templates.TemplateResponse("login.html", {"request": request})


# Run local development server if script executed directly
if __name__ == "__main__":
    import uvicorn
    # Start uvicorn server on localhost:8000
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
