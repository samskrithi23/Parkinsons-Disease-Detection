from flask import Flask, render_template, session,redirect,request, flash
from spiraldraw.app_spiral import spiral_bp
from audiofile.app_audio import audio_bp
import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
import os
import cv2
import numpy as np


app = Flask(__name__)

# Set a secret key for sessions (You can replace 'your_secret_key' with any random string)
import secrets
app.secret_key = secrets.token_hex(16)  # Generates a 32-character random key

app.register_blueprint(spiral_bp, url_prefix='/spiral')
app.register_blueprint(audio_bp, url_prefix='/audio')


@app.route('/')
def landing():
    return render_template('landing.html') 
@app.route('/about')
def about():
    return render_template('about.html')
@app.route('/userprofile')
def user_profile():
    if 'user_id' not in session:
        return redirect('/login')
    return render_template('homepage.html', email=session['email'])
# Database connection function
def get_db_connection():
    connection = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="user_login_system"
    )
    return connection


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        hashed_password = generate_password_hash(password)

        db = get_db_connection()
        cursor = db.cursor()
        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        existing_user = cursor.fetchone()

        if existing_user:
            flash('This Email Already exists. Kindly enter another one!', 'danger')
        else:
            cursor.execute("INSERT INTO users (email, password) VALUES (%s, %s)", (email, hashed_password))
            db.commit()
            flash('Registration successful. Please login.', 'success')
        
        db.close()

    return render_template('signup.html')



@app.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    if request.method == 'POST':
        email = request.form['email']
        new_password = request.form['new_password']
        hashed_password = generate_password_hash(new_password)

        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()

        if user:
            cursor.execute("UPDATE users SET password = %s WHERE email = %s", (hashed_password, email))
            connection.commit()
            flash("Password updated successfully. You can now log in.", "success")
        else:
            flash("Email not found. Please check and try again.", "danger")

        connection.close()
    
    return render_template('reset_password.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        db = get_db_connection()
        cursor = db.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()
        db.close()

        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['email'] = user['email']
            return redirect('/userprofile')
        else:
            flash('Invalid credentials', 'danger')
            return redirect('/login')
    
    return render_template('login.html')


@app.route('/start')
def home():
    # Fetch the results from the session
    spiral_result = session.get('spiral_result', None)
    audio_result = session.get('audio_result', None)
    
    # Enable the Generate Result button only if both tests are done
    generate_button_enabled = bool(spiral_result and audio_result)
    
    return render_template('index.html', 
                           spiral_result=spiral_result, 
                           audio_result=audio_result,
                           generate_button_enabled=generate_button_enabled)

@app.route('/generate_results')
def generate_results():
    print("Generating Results...")

    spiral_result = session.get('spiral_result', None)
    audio_result = session.get('audio_result', None)
    audio_waveform = session.get('waveform', None)

    print(f"Spiral Result: {spiral_result}, Audio Result: {audio_result}")

    if spiral_result == "Parkinson's" or audio_result == "Parkinson's Detected 🧠⚠️":
        overall_result = "Parkinson's Detected 🧠⚠️"
    else:
        overall_result = "Healthy ✅"

    return render_template('results.html',
                           spiral_result=spiral_result,
                           audio_result=audio_result,
                           overall_result=overall_result,
                           audio_waveform=audio_waveform)


if __name__ == '__main__':
    app.run(debug=True)
