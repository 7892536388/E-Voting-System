# Secure E-Voting System using Deep Learning

## Overview
This project is a **secure online voting system** developed using **Python, Flask, HTML, CSS, OpenCV, and Deep Learning**. It uses **facial recognition** for voter authentication and includes **OTP verification, age verification, and anti-spoofing detection** to prevent unauthorized or duplicate voting.

The goal of this system is to provide a secure, accurate, and reliable digital voting platform.

## Features

### Voter Authentication
- Face recognition-based login
- Live webcam face capture
- Registered face matching using deep learning

### Multi-Factor Security
- OTP verification
- Age verification
- Anti-spoofing (detects fake photos/videos)

### Voting System
- Secure candidate selection
- One voter can vote only once
- Vote data stored safely

### Admin Features
- Manage voters and candidates
- Monitor voting records

## Technologies Used

- **Python**
- **Flask**
- **HTML**
- **CSS**
- **OpenCV**
- **Deep Learning**
## Project Structure

```bash
E-Voting-System/
│
├── app.py
├── admins.csv
├── candidates.csv
├── voters.csv
├── votes.csv
├── check.jpg
│
├── templates/
│
├── static/
│   └── candidates/
│
├── recognition_captures/
├── spoof/
├── age/
├── db/
└── __pycache__/
## Installation

### Clone repository
```bash
git clone https://github.com/7892536388/E-Voting-System.git
cd E-Voting-System
### Create virtual environment
```bash
python -m venv venv
### Activate environment
**Windows**
```bash
venv\Scripts\activate
### Install dependencies
```bash
pip install -r requirements.txt
### Run project
```bash
python app.py
### Open browser
```bash
http://127.0.0.1:5000
## Workflow
1. User registers with details and facial data
2. Face is stored securely
3. User logs in using face recognition
4. OTP verification is completed
5. Age verification is checked
6. Anti-spoofing confirms live person
7. User casts vote
8. Duplicate voting is blocked
## Security Features
- Deep learning face authentication
- OTP verification
- Age verification
- Anti-spoofing detection
- Duplicate vote prevention
## Future Improvements
- Blockchain-based vote storage
- Cloud deployment
- Better liveness detection
- Admin analytics dashboard
## Author
**Jyothi M Dyavakkalavar**
## License

This project is for educational purposes.
