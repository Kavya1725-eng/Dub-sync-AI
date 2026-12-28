from flask import Blueprint, render_template, current_app

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def welcome():
    """Renders the standalone animated 3D welcome intro page."""
    return render_template("welcome.html")


@main_bp.route("/home")
def index():
    """Renders the landing home page with hero, features, and tech showcase."""
    return render_template("index.html")


@main_bp.route("/about")
def about():
    """Renders the detailed project information and architecture description."""
    return render_template("about.html")


@main_bp.route("/articles")
def articles():
    """Renders the knowledge hub & research articles."""
    return render_template("articles.html")

