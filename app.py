import os
import csv
import base64
import hashlib
import re
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from imutils import paths
import pickle
import threading
from spoof.test import test
import util
import random
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from age.age_detection_res10 import main as detect_age

app = Flask(__name__)
app.secret_key = 'e-voting-system-secret-key-2026'


training_result = None  # type: tuple[str, str] | None
recognition_result = None  # type: tuple[str, str] | None


FACE_RECOGNITION_AVAILABLE = False
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    print("OK")
    

# CSV files
ADMIN_CSV = 'admins.csv'
VOTERS_CSV = 'voters.csv'
CANDIDATES_CSV = 'candidates.csv'
VOTES_CSV = 'votes.csv'
DATASET_FOLDER = 'dataset'
ENCODINGS_FILE = 'encodings.pickle'
CANDIDATES_FOLDER = 'static/candidates'
db_dir = './db'
if not os.path.exists(db_dir):
    os.mkdir(db_dir)
if not os.path.exists(CANDIDATES_FOLDER):
    os.makedirs(CANDIDATES_FOLDER)

def init_csv_files():
    if not os.path.exists(ADMIN_CSV):
        with open(ADMIN_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['name', 'email', 'password', 'created_at'])
    
    if not os.path.exists(VOTERS_CSV):
        with open(VOTERS_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['name', 'email', 'phone', 'address', 'dob', 'age', 'password', 'created_at'])
    
    if not os.path.exists(CANDIDATES_CSV):
        with open(CANDIDATES_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'name', 'party_name', 'symbol', 'image', 'created_at'])
    
    if not os.path.exists(VOTES_CSV):
        with open(VOTES_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['voter_email', 'candidate_id', 'candidate_name', 'party_name', 'voted_at'])


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, hashed):
    return hash_password(password) == hashed

def read_admins():
    admins = []
    if os.path.exists(ADMIN_CSV):
        with open(ADMIN_CSV, 'r') as f:
            reader = csv.DictReader(f)
            admins = list(reader)
    return admins

def write_admin(name, email, password):
    with open(ADMIN_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, email, hash_password(password), datetime.now().strftime('%Y-%m-%d %H:%M:%S')])

def read_voters():
    voters = []
    if os.path.exists(VOTERS_CSV):
        with open(VOTERS_CSV, 'r') as f:
            reader = csv.DictReader(f)
            voters = list(reader)
    return voters

def write_voter(name, email, phone, address, dob, age, password):
    with open(VOTERS_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, email, phone, address, dob, age, hash_password(password), datetime.now().strftime('%Y-%m-%d %H:%M:%S')])

def read_candidates():
    candidates = []
    if os.path.exists(CANDIDATES_CSV):
        with open(CANDIDATES_CSV, 'r') as f:
            reader = csv.DictReader(f)
            candidates = list(reader)
    return candidates

def get_next_candidate_id():
    candidates = read_candidates()
    if not candidates:
        return 1
    max_id = max(int(c['id']) for c in candidates if c['id'].isdigit())
    return max_id + 1

def write_candidate(name, party_name, symbol, image_filename):
    candidate_id = get_next_candidate_id()
    with open(CANDIDATES_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([candidate_id, name, party_name, symbol, image_filename, datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
    return candidate_id

def delete_candidate(candidate_id):
    candidates = read_candidates()
    candidates = [c for c in candidates if c['id'] != str(candidate_id)]
    with open(CANDIDATES_CSV, 'w', newline='') as f:
        if candidates:
            writer = csv.DictWriter(f, fieldnames=['id', 'name', 'party_name', 'symbol', 'image', 'created_at'])
            writer.writeheader()
            writer.writerows(candidates)

def read_votes():
    votes = []
    if os.path.exists(VOTES_CSV):
        with open(VOTES_CSV, 'r') as f:
            reader = csv.DictReader(f)
            votes = list(reader)
    return votes

def has_voted(voter_email):
    votes = read_votes()
    for vote in votes:
        if vote['voter_email'] == voter_email:
            return True
    return False

def record_vote(voter_email, candidate_id, candidate_name, party_name):
    with open(VOTES_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([voter_email, candidate_id, candidate_name, party_name, datetime.now().strftime('%Y-%m-%d %H:%M:%S')])

def get_vote_count(candidate_id):
    votes = read_votes()
    return sum(1 for vote in votes if vote['candidate_id'] == str(candidate_id))

def get_candidate_votes():
    candidates = read_candidates()
    votes = []
    for candidate in candidates:
        vote_count = get_vote_count(candidate['id'])
        votes.append({
            'candidate': candidate,
            'vote_count': vote_count
        })
    return votes

def folder_exists(folder_path):
    return os.path.exists(folder_path) and os.path.isdir(folder_path)

def folder_image_count(folder_path):
    if not folder_exists(folder_path):
        return 0
    return len([f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

def calculate_age(dob):
    try:
        dob_date = None
        for fmt in ['%Y-%m-%d', '%d/%m/%Y', '%Y/%m/%d', '%d-%m-%Y']:
            try:
                dob_date = datetime.strptime(dob, fmt)
                break
            except ValueError:
                continue

        if dob_date is None:
            return 0

        today = datetime.now()
        age = today.year - dob_date.year

        if (today.month, today.day) < (dob_date.month, dob_date.day):
            age -= 1

        return age
    except:
        return 0


# Routes
@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/')
def index():
    candidates = read_candidates()
    voter_email = session.get('voter_email')
    user_has_voted = False
    has_already_voted = False
    verification_complete = False
    age_verification_complete = False

    print(f"DEBUG INDEX: voter_email={voter_email}, session_keys={list(session.keys())}")

    if voter_email:
        session_voted = session.get('has_voted', False)
        db_voted = has_voted(voter_email)
        user_has_voted = session_voted or db_voted
        has_already_voted = user_has_voted

        print(f"DEBUG INDEX: session_voted={session_voted}, db_voted={db_voted}, user_has_voted={user_has_voted}")

        if user_has_voted:
            verification_complete = True
            age_verification_complete = True
        elif FACE_RECOGNITION_AVAILABLE:
            verification_complete = session.get('voter_otp_verified', False)
            age_verification_complete = session.get('age_verification_complete', False)
        else:
            verification_complete = True
            age_verification_complete = True

    print(f"DEBUG INDEX: rendering with has_already_voted={has_already_voted}")

    return render_template('index.html',
                           face_recognition_available=FACE_RECOGNITION_AVAILABLE,
                           candidates=candidates,
                           has_voted=lambda x: user_has_voted,
                           has_already_voted=has_already_voted,
                           verification_complete=verification_complete,
                           age_verification_complete=age_verification_complete)

@app.route('/vote', methods=['GET', 'POST'])
def vote():
    voter_email = session.get('voter_email')

    print(f"DEBUG VOTE: voter_email={voter_email}, method={request.method}, session_keys={list(session.keys())}")

    if not voter_email:
        flash('Please login to vote. Use your registered email.', 'warning')
        return redirect(url_for('voter_login'))

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    print(f"DEBUG VOTE: session_voted={session_voted}, db_voted={db_voted}")

    if session_voted or db_voted:
        print(f"DEBUG VOTE: Redirecting to index (already voted)")
        return redirect(url_for('index'))

    # Check if coming from verification flow - if so, preserve verification status
    from_verification = request.args.get('from_verification') == 'true'

    # For POST requests, skip verification checks and process the vote
    # This prevents issues where verification flags are lost
    if request.method == 'POST':
        candidate_id = request.form.get('candidate_id')

        if not candidate_id:
            flash('Please select a candidate to vote for.', 'error')
            return redirect(url_for('vote'))

        # Find the selected candidate
        candidates = read_candidates()
        selected_candidate = None
        for candidate in candidates:
            if candidate['id'] == candidate_id:
                selected_candidate = candidate
                break

        if not selected_candidate:
            flash('Invalid candidate selected.', 'error')
            return redirect(url_for('vote'))

        # Record the vote
        record_vote(voter_email, candidate_id, selected_candidate['name'], selected_candidate['party_name'])

        print(f"DEBUG RECORD_VOTE: Vote recorded for {voter_email}, candidate={candidate_id}")

        flash(f'Vote recorded successfully for {selected_candidate["name"]} ({selected_candidate["party_name"]})!', 'success')

        # Clear ALL session flags to prevent any verification checks
        session['has_voted'] = True
        session.pop('voter_otp_verified', None)
        session.pop('age_verification_complete', None)
        session.pop('face_recognition_verified', None)
        session.pop('recognized_voter_name', None)
        session.pop('voter_name', None)

        print(f"DEBUG VOTE COMPLETE: voter_email={voter_email}, session.has_voted={session.get('has_voted')}, db.has_voted={has_voted(voter_email)}")

        # Use redirect with _fresh=True to ensure clean session state
        response = redirect(url_for('index'))
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return response

    # For GET requests, check verification
    if FACE_RECOGNITION_AVAILABLE and not session.get('voter_otp_verified'):
        # Only clear flags if NOT coming from verification flow
        if not from_verification:
            session.pop('voter_otp_verified', None)
            session.pop('age_verification_complete', None)
            session.pop('face_recognition_verified', None)
            session.pop('recognized_voter_name', None)
        print(f"DEBUG VOTE: Redirecting to face recognition (otp not verified)")
        flash('Please complete face verification and OTP verification before voting.', 'warning')
        return redirect(url_for('voter_face_recognition_page'))

    # Check if age verification is required and completed
    if FACE_RECOGNITION_AVAILABLE and not session.get('age_verification_complete'):
        print(f"DEBUG VOTE: Redirecting to age verification (age not verified)")
        flash('Please complete age verification before voting.', 'warning')
        return redirect(url_for('voter_age_verification_page'))

    candidates = read_candidates()
    return render_template('user_voting.html',
                           candidates=candidates,
                           voter_email=voter_email)

    candidates = read_candidates()
    
    if request.method == 'POST':
        candidate_id = request.form.get('candidate_id')
        
        if not candidate_id:
            flash('Please select a candidate to vote for.', 'error')
            return redirect(url_for('vote'))
        
        # Find the selected candidate
        selected_candidate = None
        for candidate in candidates:
            if candidate['id'] == candidate_id:
                selected_candidate = candidate
                break
        
        if not selected_candidate:
            flash('Invalid candidate selected.', 'error')
            return redirect(url_for('vote'))
        
        # Record the vote
        record_vote(voter_email, candidate_id, selected_candidate['name'], selected_candidate['party_name'])

        print(f"DEBUG RECORD_VOTE: Vote recorded for {voter_email}, candidate={candidate_id}")

        flash(f'Vote recorded successfully for {selected_candidate["name"]} ({selected_candidate["party_name"]})!', 'success')

        # Clear ALL session flags to prevent any verification checks
        session['has_voted'] = True
        session.pop('voter_otp_verified', None)
        session.pop('age_verification_complete', None)
        session.pop('face_recognition_verified', None)
        session.pop('recognized_voter_name', None)
        session.pop('voter_name', None)

        print(f"DEBUG VOTE COMPLETE: voter_email={voter_email}, session.has_voted={session.get('has_voted')}, db.has_voted={has_voted(voter_email)}")

        # Use redirect with _fresh=True to ensure clean session state
        response = redirect(url_for('index'))
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return response
    
    return render_template('user_voting.html', 
                           candidates=candidates,
                           voter_email=voter_email)

@app.route('/check/vote/status')
def check_vote_status():
    voter_email = session.get('voter_email')
    if not voter_email:
        return jsonify({'has_voted': False})
    
    return jsonify({'has_voted': has_voted(voter_email)})

@app.route('/voter/login', methods=['GET', 'POST'])
def voter_login():
    if request.method == 'POST':
        email = request.form['email']
        
        # Validate email exists in voters
        voters = read_voters()
        voter_found = False
        voter_name = None
        for voter in voters:
            if voter['email'] == email:
                voter_found = True
                voter_name = voter['name']
                break
        
        if not voter_found:
            flash('This email is not registered as a voter.', 'error')
            return redirect(url_for('voter_login'))
        
        # Check if already voted
        if has_voted(email):
            flash('You have already voted.', 'warning')
            session['voter_email'] = email
            return redirect(url_for('index'))
        
        # Store email in session for face recognition
        session['voter_email'] = email
        session['voter_name'] = voter_name
        
        # Check if face recognition is available
        if not FACE_RECOGNITION_AVAILABLE:
            flash('Face recognition is not available. You can now cast your vote.', 'success')
            return redirect(url_for('vote'))
        
        # Redirect to voter face recognition page for authentication
        return redirect(url_for('voter_face_recognition_page'))
    
    return render_template('voter_login.html')

@app.route('/voter/logout')
def voter_logout():
    session.pop('voter_email', None)
    session.pop('has_voted', None)
    session.pop('voter_name', None)
    session.pop('face_recognition_verified', None)
    session.pop('voter_otp_verified', None)
    session.pop('age_verification_complete', None)
    session.pop('recognized_voter_name', None)
    session.pop('otp_verified', None)
    flash('Logged out successfully.', 'info')
    return redirect(url_for('index'))

@app.route('/admin/register', methods=['GET', 'POST'])
def admin_register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
            return redirect(url_for('admin_register'))
        
        admins = read_admins()
        for admin in admins:
            if admin['email'] == email:
                flash('Admin with this email already exists!', 'error')
                return redirect(url_for('admin_register'))
        
        write_admin(name, email, password)
        flash('Admin registered successfully!', 'success')
        return redirect(url_for('admin_login'))
    
    return render_template('admin_register.html')

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        admins = read_admins()
        for admin in admins:
            if admin['email'] == email and verify_password(password, admin['password']):
                session['admin_logged_in'] = True
                session['admin_name'] = admin['name']
                session['admin_email'] = admin['email']
                flash('Login successful!', 'success')
                return redirect(url_for('dashboard'))
        
        flash('Invalid email or password!', 'error')
        return redirect(url_for('admin_login'))
    
    return render_template('admin_login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if not session.get('admin_logged_in'):
        flash('Please login first!', 'error')
        return redirect(url_for('admin_login'))
    
    voters = read_voters()
    admins = read_admins()
    candidates = read_candidates()
    
    # Vote statistics
    vote_results = get_candidate_votes()
    total_votes = sum(result['vote_count'] for result in vote_results)
    total_voters = len(voters)
    turnout_percentage = round((total_votes / total_voters * 100), 1) if total_voters > 0 else 0
    
    # Find leading candidate
    leading_candidate = "N/A"
    max_votes = 0
    for result in vote_results:
        if result['vote_count'] > max_votes:
            max_votes = result['vote_count']
            leading_candidate = f"{result['candidate']['name']} ({result['candidate']['party_name']})"
    
    return render_template('dashboard.html', 
                         voters=voters, 
                         admins=admins,
                          candidates=candidates,
                          vote_results=vote_results,
                          total_votes=total_votes,
                          turnout_percentage=turnout_percentage,
                          leading_candidate=leading_candidate,
                          folder_exists=folder_exists,
                          folder_image_count=folder_image_count)

def save_face_encoding(frame,name):
    encodings = face_recognition.face_encodings(frame)

    if len(encodings) > 0:
        embeddings = encodings[0]
        file_path = os.path.join(db_dir, '{}.pickle'.format(name))
        with open(file_path, 'wb') as file:
            pickle.dump(embeddings, file)

        status = True
    else:
        status = False

    return status

#MARK: Reg Voter
@app.route('/register/voter', methods=['GET', 'POST'])
def register_voter():
    if not session.get('admin_logged_in'):
        flash('Please login first!', 'error')
        return redirect(url_for('admin_login'))
    
    if request.method == 'POST':
        name = request.form['name'].strip()
        email = request.form['email']
        phone = request.form['phone']
        address = request.form['address']
        dob = request.form['dob']
        age = request.form['age']
        password = request.form['password']
        captured_images = request.form.get('captured_images', '[]')
        
        voters = read_voters()
        for voter in voters:
            if voter['email'] == email:
                flash('Voter with this email already exists!', 'error')
                return redirect(url_for('register_voter'))
        
        write_voter(name, email, phone, address, dob, age, password)
        
        # Store single captured image in variable
        saved_image = None
        import json
        images = json.loads(captured_images)
        if images and len(images) == 1:
            saved_image = images[0]  # Store the single image in variable
            image_data = saved_image.split(',')[1]
            image_bytes = base64.b64decode(image_data)
            
            # Convert to numpy array and save with OpenCV
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            cv2.imwrite("check.jpg", img)
            status = save_face_encoding(img,name)
            if(status):
                flash('Voter registered successfully with face image!', 'success')
            else:
                flash('Face not detected, try again!', 'warning')

        else:
            flash('Voter registered but face image was not saved properly!', 'warning')
        
        return redirect(url_for('dashboard'))
    
    return render_template('register_voter.html', face_recognition_available=FACE_RECOGNITION_AVAILABLE)

@app.route('/register/candidate', methods=['GET', 'POST'])
def register_candidate():
    if not session.get('admin_logged_in'):
        flash('Please login first!', 'error')
        return redirect(url_for('admin_login'))
    
    if request.method == 'POST':
        name = request.form['name'].strip()
        party_name = request.form['party_name'].strip()
        symbol = request.form['symbol'].strip()
        candidate_image = request.form.get('candidate_image', '')
        
        if not name or not party_name or not symbol:
            flash('All fields are required!', 'error')
            return redirect(url_for('register_candidate'))
        
        candidates = read_candidates()
        for candidate in candidates:
            if candidate['name'].lower() == name.lower():
                flash('Candidate with this name already exists!', 'error')
                return redirect(url_for('register_candidate'))
        
        # Handle image upload
        image_filename = None
        if candidate_image:
            try:
                import json
                images = json.loads(candidate_image)
                if images:
                    image_data = images[0].split(',')[1]
                    image_bytes = base64.b64decode(image_data)
                    nparr = np.frombuffer(image_bytes, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    # Save image with candidate name
                    safe_name = secure_filename(name)
                    image_filename = f"{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    image_path = os.path.join(CANDIDATES_FOLDER, image_filename)
                    cv2.imwrite(image_path, img)
            except Exception as e:
                flash(f'Error saving candidate image: {str(e)}', 'error')
                return redirect(url_for('register_candidate'))
        
        write_candidate(name, party_name, symbol, image_filename)
        flash(f'Candidate {name} registered successfully!', 'success')
        return redirect(url_for('dashboard'))
    
    return render_template('register_candidate.html')

@app.route('/view/candidates')
def view_candidates():
    if not session.get('admin_logged_in'):
        flash('Please login first!', 'error')
        return redirect(url_for('admin_login'))
    
    candidates = read_candidates()
    return render_template('view_candidates.html', candidates=candidates)

@app.route('/view/voters')
def view_voters():
    if not session.get('admin_logged_in'):
        flash('Please login first!', 'error')
        return redirect(url_for('admin_login'))
    
    voters = read_voters()
    return render_template('view_voters.html', voters=voters, folder_exists=folder_exists, folder_image_count=folder_image_count)

@app.route('/voter/face/recognition')
def voter_face_recognition_page():
    """Face recognition page for voters before voting"""
    voter_email = session.get('voter_email')
    voter_name = session.get('voter_name')

    if not voter_email:
        flash('Please login first!', 'error')
        return redirect(url_for('voter_login'))

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        flash('You have already voted.', 'warning')
        return redirect(url_for('index'))

    return render_template('voter_face_recognition.html',
                           face_recognition_available=FACE_RECOGNITION_AVAILABLE,
                           voter_email=voter_email,
                            voter_name=voter_name)

@app.route('/voter/age/verification')
def voter_age_verification_page():
    """Age verification page for voters after face recognition and OTP"""
    voter_email = session.get('voter_email')
    recognized_name = session.get('recognized_voter_name')

    if not voter_email:
        flash('Please login first!', 'error')
        return redirect(url_for('voter_login'))

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        flash('You have already voted.', 'warning')
        return redirect(url_for('index'))

    if not session.get('voter_otp_verified'):
        flash('Please complete face verification and OTP verification first!', 'warning')
        return redirect(url_for('voter_face_recognition_page'))

    if not recognized_name:
        flash('Face verification not completed!', 'error')
        return redirect(url_for('voter_face_recognition_page'))

    return render_template('voter_age_verification.html',
                           face_recognition_available=FACE_RECOGNITION_AVAILABLE,
                           voter_name=recognized_name,
                           voter_email=voter_email)

@app.route('/voter/capture_age_verification', methods=['POST'])
def voter_capture_age_verification():
    """Handle age verification image capture for voters"""
    voter_email = session.get('voter_email')

    if not voter_email:
        return jsonify({'success': False, 'message': 'Please login first', 'redirect': True, 'redirect_url': url_for('voter_login')})

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        return jsonify({'success': False, 'message': 'You have already voted', 'redirect': True, 'redirect_url': url_for('index')})

    if not session.get('voter_otp_verified'):
        return jsonify({'success': False, 'message': 'Please complete verification first', 'redirect': True, 'redirect_url': url_for('voter_face_recognition_page')})
    
    try:
        data = request.get_json()
        image_data = data.get('image_data')
        
        if not image_data:
            return jsonify({'success': False, 'message': 'No image data provided'})
        
        # Remove data URL prefix
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is not None:
            # Get age from the image
            age = detect_age(img)
            
            if age is not None:
                return jsonify({'success': True, 'age': age})
            else:
                return jsonify({'success': False, 'message': 'Could not detect age. Please try again.'})
        else:
            return jsonify({'success': False, 'message': 'Failed to decode image'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/voter/calculate_average_age', methods=['POST'])
def voter_calculate_average_age():
    """Calculate average age for voters"""
    voter_email = session.get('voter_email')

    if not voter_email:
        return jsonify({'success': False, 'message': 'Please login first', 'redirect': True, 'redirect_url': url_for('voter_login')})

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        return jsonify({'success': False, 'message': 'You have already voted', 'redirect': True, 'redirect_url': url_for('index')})
    
    try:
        data = request.get_json()
        ages = data.get('ages', [])
        
        if not ages or len(ages) == 0:
            return jsonify({'success': False, 'message': 'No age data provided'})
        
        # Calculate average age
        average_age = sum(ages) / len(ages)
        
        print(f"Average age calculated: {average_age:.2f}")
        print(f"Individual ages: {ages}")
        
        return jsonify({
            'success': True, 
            'average_age': round(average_age, 2),
            'individual_ages': ages
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/voter/verify_voter_eligibility', methods=['POST'])
def voter_verify_voter_eligibility():
    """Verify voter eligibility based on detected age for voters"""
    voter_email = session.get('voter_email')
    recognized_name = session.get('recognized_voter_name')

    if not voter_email:
        return jsonify({'success': False, 'message': 'Please login first', 'redirect': True, 'redirect_url': url_for('voter_login')})

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        return jsonify({'success': False, 'message': 'You have already voted', 'redirect': True, 'redirect_url': url_for('index')})

    if not recognized_name:
        return jsonify({'success': False, 'message': 'Face verification not completed', 'redirect': True, 'redirect_url': url_for('voter_face_recognition_page')})
    
    try:
        data = request.get_json()
        detected_age = data.get('detected_age')
        
        if detected_age is None:
            return jsonify({'success': False, 'message': 'No detected age provided'})
        
        # Fetch voter data from voters.csv
        voters = read_voters()
        voter = None
        for v in voters:
            if v['email'] == voter_email:
                voter = v
                break
        
        if not voter:
            return jsonify({'success': False, 'message': 'Voter not found in database.'})
        
        # Get DOB from voter record
        dob = voter.get('dob', '')
        if not dob:
            return jsonify({'success': False, 'message': 'Voter DOB not found in records.'})
        
        # Calculate expected age from DOB
        try:
            # Try different date formats
            dob_date = None
            for fmt in ['%Y-%m-%d', '%d/%m/%Y', '%Y/%m/%d', '%d-%m-%Y']:
                try:
                    dob_date = datetime.strptime(dob, fmt)
                    break
                except ValueError:
                    continue
            
            if dob_date is None:
                return jsonify({'success': False, 'message': 'Invalid DOB format in records.'})
            
            today = datetime.now()
            expected_age = today.year - dob_date.year
            
            # Adjust if birthday hasn't occurred this year yet
            if (today.month, today.day) < (dob_date.month, dob_date.day):
                expected_age -= 1
                
        except Exception as e:
            return jsonify({'success': False, 'message': f'Error calculating age from DOB: {str(e)}'})
        
        # Compare ages with ±4 years tolerance
        age_difference = abs(detected_age - expected_age)
        
        # Check eligibility criteria:
        # 1. Detected age must be ≥ 18
        # 2. Age difference must be within ±4 years
        is_eligible = (detected_age >= 18) and (age_difference <= 4)
        
        result = {
            'success': True,
            'detected_age': round(detected_age, 2),
            'expected_age': expected_age,
            'age_difference': round(age_difference, 2),
            'is_eligible': is_eligible,
            'voter_name': recognized_name,
            'voter_dob': dob,
            'message': ''
        }
        
        if is_eligible:
            result['message'] = f'ELIGIBLE: Age verified successfully! Detected age ({detected_age:.1f}) matches recorded age ({expected_age}) within ±4 years tolerance.'
            # Store age verification complete in session
            session['age_verification_complete'] = True
        else:
            if detected_age < 18:
                result['message'] = f'NOT ELIGIBLE: Detected age ({detected_age:.1f}) is below 18 years.'
            else:
                result['message'] = f'NOT ELIGIBLE: Age mismatch. Detected age ({detected_age:.1f}) differs from recorded age ({expected_age}) by {age_difference:.1f} years (tolerance: ±4 years).'
            session['age_verification_complete'] = False
        
        print(f"Voter eligibility check: {result}")
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/voter/otp/verification')
def voter_otp_verification_page():
    """OTP verification page for voters after face recognition"""
    voter_email = session.get('voter_email')

    if not voter_email:
        flash('Please login first!', 'error')
        return redirect(url_for('voter_login'))

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        flash('You have already voted.', 'warning')
        return redirect(url_for('index'))

    if not session.get('face_recognition_verified'):
        flash('Please complete face recognition first!', 'error')
        return redirect(url_for('voter_face_recognition_page'))

    return render_template('voter_otp_verification.html', voter_email=voter_email)

@app.route('/voter/verify_otp', methods=['POST'])
def voter_verify_otp():
    """Verify OTP for voters after face recognition"""
    voter_email = session.get('voter_email')

    if not voter_email:
        return jsonify({'success': False, 'message': 'Please login first', 'redirect': True, 'redirect_url': url_for('voter_login')})

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        return jsonify({'success': False, 'message': 'You have already voted', 'redirect': True, 'redirect_url': url_for('index')})

    if not session.get('face_recognition_verified'):
        return jsonify({'success': False, 'message': 'Please complete face recognition first', 'redirect': True, 'redirect_url': url_for('voter_face_recognition_page')})
    
    try:
        data = request.get_json()
        otp = data.get('otp')
        
        if not otp:
            return jsonify({'success': False, 'message': 'No OTP provided'})
        
        # Get stored OTP from session
        stored_otp = session.get('generated_otp')
        
        if not stored_otp:
            return jsonify({'success': False, 'message': 'OTP expired or not generated. Please try face recognition again.'})
        
        # Validate OTP format
        if len(str(otp)) != 4 or not str(otp).isdigit():
            return jsonify({'success': False, 'message': 'Invalid OTP format. Please enter a 4-digit number.'})
        
        # Check if OTP matches
        if int(otp) == stored_otp:
            session['voter_otp_verified'] = True
            session.pop('generated_otp', None)  # Clear OTP after verification

            # Clear face recognition verified flag as we've now completed the full auth
            session.pop('face_recognition_verified', None)

            print(f"DEBUG OTP: voter_otp_verified set to True, session keys: {list(session.keys())}")

            return jsonify({
                'success': True,
                'message': 'OTP verified successfully! Redirecting to age verification...',
                'redirect_url': url_for('voter_age_verification_page')
            })
        else:
            return jsonify({'success': False, 'message': 'Invalid OTP. Please try again.'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/resend_otp', methods=['POST'])
def resend_otp():
    """Resend OTP for voters"""
    try:
        email = session.get('voter_email')
        if not email:
            return jsonify({'success': False, 'message': 'No email found in session'})
        
        # Clear old OTP before generating new one
        session.pop('generated_otp', None)
        
        # Resend OTP
        send_email(email)
        return jsonify({'success': True, 'message': 'OTP has been resent. Please check your email.'})
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

def send_email(email):
    otp = random.randint(1000, 9999)
    print("OTP: ", otp)
    session['generated_otp'] = otp  # Store OTP in session for validation

    sender_email = "dyavakkalavarjyothi@gmail.com"
    sender_password = "rkenvuffjwfxgteq"  # Paste your App Password here
    receiver_email = email
    subject = "OTP for E-Voting"
    body = "Your OTP is "+str(otp)

    # 2. Create the Email Object
    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = receiver_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    try:
        # 3. Connect to the Gmail SMTP Server
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()  # Upgrade the connection to a secure encrypted SSL/TLS connection
        
        # 4. Login and Send
        server.login(sender_email, sender_password)
        server.send_message(msg)
        print("Email sent successfully!")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        # 5. Close the connection
        server.quit()

def find_email(name):
    detail = None
    val = None
    voters = read_voters()
    for voter in voters:
        if voter['name'] == name:
            print("match found")
            # print(voter['name'])
            val = voter['email']
            detail = True
            break
        else:
            print("no match")
            detail = None

    if(detail):
        print(val)
    return val

def recognize_face(frame):
    email = None
    name = None
    label = test(
                image=frame,
                model_dir='E:/E_voting/spoof/resources/anti_spoof_models',
                device_id=0
                )

    if label == 1:

        name = util.recognize(frame, db_dir)

        if name in ['unknown_person', 'no_persons_found']:
            print('Error...', 'Unknown user. Please register new user or try again.')
            status = "Unknown person"
        else:
            print('Welcome back !', 'Welcome, {}.'.format(name))
            email = find_email(name)
            if(email):
                status = 'Welcome back !', 'Welcome, {}. OTP sent to {}'.format(name,email)
                print("email found")
                send_email(email)
            else:
                status = 'Welcome back !', 'Welcome, {}. Your email address not found'.format(name)
                print("Email not found")
    else:
        print('Hey, you are a spoofer!', 'You are fake !')
        status = "Spoof detected"
    return status, name

#MARK: Rec capture
@app.route('/capture_recognition_image', methods=['POST'])
def capture_recognition_image():
    if not session.get('admin_logged_in'):
        return jsonify({'success': False, 'message': 'Unauthorized'})
    
    try:
        data = request.get_json()
        image_data = data.get('image_data')
        
        if not image_data:
            return jsonify({'success': False, 'message': 'No image data provided'})
        
        # Create recognition captures directory
        recognition_dir = 'recognition_captures'
        os.makedirs(recognition_dir, exist_ok=True)
        
        # Remove data URL prefix
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array and save with OpenCV
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is not None:
            # Generate unique filename with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = os.path.join(recognition_dir, f"captured_face_{timestamp}.jpg")
            cv2.imwrite(filename, img)
            status_tuple, recognized_name = recognize_face(img)
            
            # Convert status tuple to string properly
            if isinstance(status_tuple, tuple):
                status_str = ' '.join(str(s) for s in status_tuple)
            else:
                status_str = str(status_tuple)
            
            # Check if face recognition was successful
            if "Welcome back" in status_str and "OTP sent" in status_str:
                # Store recognized voter name in session
                session['recognized_voter_name'] = recognized_name
                
                # Extract email from status for session
                email_match = re.search(r'OTP sent to (\S+)', status_str)
                if email_match:
                    session['voter_email'] = email_match.group(1)
                    session['otp_verified'] = False
                
                return jsonify({
                    'success': True, 
                    'message': f'Face recognized successfully! {status_str}', 
                    'redirect': True,
                    'redirect_url': url_for('age_verification_page')
                })
            else:
                return jsonify({'success': False, 'message': f'Face recognition failed: {status_str}', 'redirect': False})
        else:
            return jsonify({'success': False, 'message': 'Failed to decode image'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/voter/capture_recognition_image', methods=['POST'])
def voter_capture_recognition_image():
    """Handle face recognition for voters before voting"""
    voter_email = session.get('voter_email')

    if not voter_email:
        return jsonify({'success': False, 'message': 'Please login first', 'redirect': True, 'redirect_url': url_for('voter_login')})

    # Check BOTH session and database for voted status
    session_voted = session.get('has_voted', False)
    db_voted = has_voted(voter_email)

    if session_voted or db_voted:
        return jsonify({'success': False, 'message': 'You have already voted', 'redirect': True, 'redirect_url': url_for('index')})
    
    try:
        data = request.get_json()
        image_data = data.get('image_data')
        
        if not image_data:
            return jsonify({'success': False, 'message': 'No image data provided'})
        
        # Create recognition captures directory
        recognition_dir = 'recognition_captures'
        os.makedirs(recognition_dir, exist_ok=True)
        
        # Remove data URL prefix
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array and save with OpenCV
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is not None:
            # Generate unique filename with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = os.path.join(recognition_dir, f"voter_face_{timestamp}.jpg")
            cv2.imwrite(filename, img)
            status_tuple, recognized_name = recognize_face(img)
            
            # Convert status tuple to string properly
            if isinstance(status_tuple, tuple):
                status_str = ' '.join(str(s) for s in status_tuple)
            else:
                status_str = str(status_tuple)
            
            # Debug print
            print(f"Status tuple: {status_tuple}")
            print(f"Status string: {status_str}")
            
            # Check if face recognition was successful
            if "Welcome back" in status_str and "OTP sent" in status_str:
                # Verify the recognized email matches the logged-in voter
                email_match = re.search(r'OTP sent to (\S+)', status_str)
                if email_match:
                    recognized_email = email_match.group(1)
                    
                    # Check if the recognized voter matches the logged-in voter
                    if recognized_email == voter_email:
                        session['face_recognition_verified'] = True
                        session['recognized_voter_name'] = recognized_name
                        session['otp_verified'] = False
                        
                        return jsonify({
                            'success': True, 
                            'message': f'Face verified successfully! {status_str}', 
                            'redirect': True,
                            'redirect_url': url_for('voter_otp_verification_page')
                        })
                    else:
                        return jsonify({
                            'success': False, 
                            'message': f'Face does not match the logged-in voter. Please try again.',
                            'redirect': False
                        })
                else:
                    return jsonify({'success': False, 'message': 'Could not extract email from recognition', 'redirect': False})
            elif "Unknown" in status_str or "unknown" in status_str:
                return jsonify({'success': False, 'message': 'Face not recognized. Please ensure you are registered and try again.', 'redirect': False})
            elif "Spoof" in status_str:
                return jsonify({'success': False, 'message': 'Spoof detected. Please use a real face.', 'redirect': False})
            else:
                return jsonify({'success': False, 'message': f'Face recognition failed: {status_str}', 'redirect': False})
        else:
            return jsonify({'success': False, 'message': 'Failed to decode image'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.context_processor
def utility_functions():
    return dict(folder_exists=folder_exists, folder_image_count=folder_image_count, calculate_age=calculate_age)

if __name__ == '__main__':
    init_csv_files()
    os.makedirs(DATASET_FOLDER, exist_ok=True)


    app.run(debug=True, host='0.0.0.0', port=5001)