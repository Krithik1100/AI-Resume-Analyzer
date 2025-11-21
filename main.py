# main.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import PyPDF2
import docx2txt
import re
from sentence_transformers import SentenceTransformer, util

# --- Initialize Flask App and AI Model ---
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing

# Load the pre-trained Sentence Transformer model. 
# This is done once when the server starts for efficiency.
print("Loading sentence transformer model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded successfully.")

# --- Helper Functions for Text Extraction ---

def extract_text_from_pdf(file_path):
    """Extracts text from a PDF file."""
    text = ""
    try:
        with open(file_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return None
    return text

def extract_text_from_docx(file_path):
    """Extracts text from a DOCX file."""
    try:
        text = docx2txt.process(file_path)
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return None
    return text

def extract_text_from_file(file_path):
    """Extracts text from a file based on its extension."""
    if file_path.endswith(".pdf"):
        return extract_text_from_pdf(file_path)
    elif file_path.endswith(".docx"):
        return extract_text_from_docx(file_path)
    else:
        return None

# --- UPGRADED Core Logic Functions using AI Model ---

def suggest_jobs_ai(resume_text):
    """Suggests job roles by comparing resume to job descriptions using semantic similarity."""
    # Descriptions that represent the core of each job role
    job_descriptions = {
        "Data Analyst": "Analyzing data using SQL, Python, R, and creating dashboards with tools like Tableau or Power BI. Focus on statistics, data visualization, and reporting insights.",
        "Backend Developer": "Building server-side logic, databases, and APIs using languages like Python, Java, Node.js. Working with frameworks, REST APIs, and database management (SQL, NoSQL).",
        "Frontend Developer": "Creating user interfaces and web experiences with HTML, CSS, and JavaScript. Using frameworks like React, Angular, or Vue to build responsive and interactive applications.",
        "ML Engineer": "Designing, building, and deploying machine learning models. Requires strong Python skills and experience with libraries like TensorFlow, PyTorch, and Scikit-learn. Involves data preprocessing, model training, and evaluation.",
        "DevOps Engineer": "Automating and managing the software development lifecycle. Working with cloud platforms (AWS, Azure, GCP), containerization (Docker, Kubernetes), and CI/CD tools (Jenkins, Terraform).",
        "UI/UX Designer": "Focusing on user experience and user interface design. Creating wireframes, prototypes, and visual designs using tools like Figma, Sketch, or Adobe XD. Understanding user research and usability testing."
    }
    
    # Generate embeddings for the resume and all job descriptions
    resume_embedding = model.encode(resume_text, convert_to_tensor=True)
    job_embeddings = {role: model.encode(desc, convert_to_tensor=True) for role, desc in job_descriptions.items()}
    
    # Calculate cosine similarity between the resume and each job description
    similarities = {role: util.pytorch_cos_sim(resume_embedding, job_embedding).item() for role, job_embedding in job_embeddings.items()}
    
    # Sort jobs by similarity score in descending order
    sorted_jobs = sorted(similarities.items(), key=lambda item: item[1], reverse=True)
    
    # Return the top 3 suggestions
    return [job for job, score in sorted_jobs[:3]]

def calculate_fit_score_ai(resume_text, jd_text):
    """Calculates a more accurate fit score using semantic similarity."""
    if not resume_text or not jd_text:
        return 0
        
    # Generate embeddings for both the resume and the job description
    resume_embedding = model.encode(resume_text, convert_to_tensor=True)
    jd_embedding = model.encode(jd_text, convert_to_tensor=True)
    
    # Calculate cosine similarity
    similarity = util.pytorch_cos_sim(resume_embedding, jd_embedding).item()
    
    # Scale to percentage
    return round(similarity * 100, 2)

def score_resume(resume_text):
    """Scores the resume based on predefined structural criteria (this logic remains the same)."""
    score = 0
    criteria_met = []
    
    resume_text_lower = resume_text.lower()

    # 1. Key Sections (20 points each, max 60)
    if re.search(r'\bskills\b', resume_text_lower):
        score += 20
        criteria_met.append("Skills section found.")
    if re.search(r'\beducation\b', resume_text_lower):
        score += 20
        criteria_met.append("Education section found.")
    if re.search(r'\bexperience\b|\bwork history\b', resume_text_lower):
        score += 20
        criteria_met.append("Experience section found.")

    # 2. Action Verbs (20 points)
    action_verbs = ['developed', 'managed', 'led', 'created', 'implemented', 'achieved', 'analyzed', 'designed', 'optimized', 'launched']
    if any(verb in resume_text_lower for verb in action_verbs):
        score += 20
        criteria_met.append("Contains strong action verbs.")

    # 3. Measurable Results (10 points) - simple check for numbers
    if re.search(r'\d+', resume_text_lower):
        score += 10
        criteria_met.append("Includes measurable results (e.g., numbers, percentages).")

    # 4. Formatting/Length (10 points) - ideal length 400-800 words
    word_count = len(resume_text.split())
    if 400 <= word_count <= 800:
        score += 10
        criteria_met.append(f"Good length ({word_count} words).")
    
    feedback = " ".join(criteria_met) if criteria_met else "No specific sections or action verbs found. Consider adding Skills, Education, and Experience sections."
    return {"score": min(score, 100), "feedback": feedback}

# --- API Endpoints ---

@app.route('/analyze', methods=['POST'])
def analyze_resume():
    """Master endpoint to handle all analysis types."""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    task = request.form.get('task')

    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if not task:
        return jsonify({"error": "No task specified"}), 400

    upload_folder = 'uploads'
    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)
    file_path = os.path.join(upload_folder, file.filename)
    file.save(file_path)

    resume_text = extract_text_from_file(file_path)
    os.remove(file_path)

    if resume_text is None or not resume_text.strip():
        return jsonify({"error": "Unsupported file type or empty resume"}), 400

    # --- Task-based Logic ---
    if task == 'suggest_jobs':
        suggestions = suggest_jobs_ai(resume_text)
        return jsonify({"task": "Job Suggestions", "suggestions": suggestions})

    elif task == 'fit_score':
        jd_text = request.form.get('jd')
        if not jd_text:
            return jsonify({"error": "Job Description is required for fit score"}), 400
        score = calculate_fit_score_ai(resume_text, jd_text)
        return jsonify({"task": "Job Fit Score", "score": score})

    elif task == 'resume_score':
        result = score_resume(resume_text)
        return jsonify({"task": "Resume Score", "score": result['score'], "feedback": result['feedback']})

    else:
        return jsonify({"error": "Invalid task specified"}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5001)
