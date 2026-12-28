import os
from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import login_user, logout_user, login_required, current_user
from database.db import db
from models.user import User
from models.job import DubbingJob
from utils.validators import validate_email
from utils.logger import logger

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """User authentication route."""
    if current_user.is_authenticated:
        return redirect(url_for("auth.dashboard"))

    if request.method == "POST":
        email_or_username = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        if not email_or_username or not password:
            flash("Please provide both email/username and password.", "danger")
            return render_template("auth/login.html")

        # Find by email or username
        user = User.query.filter(
            (User.email == email_or_username.lower()) | (User.username == email_or_username)
        ).first()

        if user and user.check_password(password):
            if not user.is_active:
                flash("Your account has been deactivated. Please contact support.", "warning")
                return render_template("auth/login.html")

            login_user(user, remember=remember)
            flash(f"Welcome back, {user.username}!", "success")
            logger.info(f"User {user.username} logged in successfully.")
            
            next_page = request.args.get("next")
            return redirect(next_page or url_for("auth.dashboard"))
        else:
            flash("Invalid email/username or password.", "danger")

    return render_template("auth/login.html")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """New user registration route."""
    if current_user.is_authenticated:
        return redirect(url_for("auth.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validations
        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("auth/register.html")

        if len(username) < 3:
            flash("Username must be at least 3 characters long.", "danger")
            return render_template("auth/register.html")

        if not validate_email(email):
            flash("Please enter a valid email address.", "danger")
            return render_template("auth/register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("auth/register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("auth/register.html")

        # Check existing user
        if User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "warning")
            return render_template("auth/register.html")

        if User.query.filter_by(username=username).first():
            flash("Username is already taken.", "warning")
            return render_template("auth/register.html")

        # Create new user
        new_user = User(username=username, email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()

        flash("Account created successfully! You can now log in.", "success")
        logger.info(f"New user registered: {username} ({email})")
        return redirect(url_for("auth.login"))

    return render_template("auth/register.html")


@auth_bp.route("/logout")
@login_required
def logout():
    """Logs out current user."""
    username = current_user.username
    logout_user()
    flash("You have been logged out.", "info")
    logger.info(f"User {username} logged out.")
    return redirect(url_for("main.index"))


@auth_bp.route("/dashboard")
@login_required
def dashboard():
    """User personal dashboard showing real account jobs and statuses."""
    user_jobs = DubbingJob.query.filter_by(user_id=current_user.id).order_by(DubbingJob.created_at.desc()).all()

    total_jobs = len(user_jobs)
    completed_jobs = sum(1 for j in user_jobs if j.status in ("completed", "COMPLETED"))
    failed_jobs = sum(1 for j in user_jobs if j.status in ("failed", "FAILED"))
    in_progress_jobs = total_jobs - completed_jobs - failed_jobs

    output_available_map = {
        j.id: bool(j.output_video_path and os.path.isfile(j.output_video_path) and os.path.getsize(j.output_video_path) > 0)
        for j in user_jobs
    }

    return render_template(
        "dashboard.html",
        jobs=user_jobs,
        total_jobs=total_jobs,
        completed_jobs=completed_jobs,
        in_progress_jobs=in_progress_jobs,
        failed_jobs=failed_jobs,
        output_available_map=output_available_map
    )


@auth_bp.route("/account")
@auth_bp.route("/profile")
@login_required
def account():
    """User account details and statistics page."""
    user_jobs = DubbingJob.query.filter_by(user_id=current_user.id).all()
    total_jobs = len(user_jobs)
    completed_jobs = sum(1 for j in user_jobs if j.status in ("completed", "COMPLETED"))
    
    return render_template(
        "account.html",
        total_jobs=total_jobs,
        completed_jobs=completed_jobs
    )
