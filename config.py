from pathlib import Path


# =========================================================
# Configuration
# =========================================================

COURSE_URL = (
    "https://studenthandbook.westernsydney.edu.au/"
    "course/2026/3769"
)

EMBEDDING_MODEL = "mxbai-embed-large"
ANSWER_MODEL = "llama3.2:3b"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# Increase this number whenever extraction logic changes.
# Pages saved with an older version are automatically refreshed.
EXTRACTION_VERSION = 2

DATABASE_PATH = str(
    Path(__file__).resolve().parent
    / "western_sydney_chroma"
)

COLLECTION_NAME = "western_sydney_lazy_v1"


# =========================================================
# Core subjects
# =========================================================

CORE_SUBJECTS = {
    "NATS1019": "Scientific Literacy",
    "COMP1014": "Thinking About Data",
    "MATH1006": "Discrete Mathematics",
    "COMP1005": "Programming Fundamentals",
    "MATH1014": "Mathematics 1A",
    "COMP2025": "Introduction to Data Science",
    "COMP1013": "Analytics Programming",
    "COMP2026": "Visual Analytics",
    "COMP3032": "Machine Learning",
    "INFS2001": "Database Design and Development",
    "COMP3020": "Social Web Analytics",
    "COMP2023": "Mathematical Programming",
    "COMP3002": "Applications of Big Data",
    "MATH3011": "Probabilistic Models and Inference",
    "INFO3019": "Project Management",
    "COMP3035": "Discovery Project",
}


# =========================================================
# Elective subjects currently included
# =========================================================

ELECTIVE_SUBJECTS = {
    "INFO3002": "INFO3002",
    "COMP2004": "COMP2004",
}


ALL_SUBJECT_CODES = {
    **CORE_SUBJECTS,
    **ELECTIVE_SUBJECTS,
}


# =========================================================
# Recommended minors
# =========================================================

MINORS = {
    "Artificial Intelligence, Minor":
        "ArtificialIntelligenceMinor",

    "Astroinformatics, Minor":
        "AstroinformaticsMinor",

    "Creative Leadership, Minor":
        "CreativeLeadershipMinor",

    "Critical and Systems Thinking, Minor":
        "CriticalandSystemsThinkingMinor",

    "Cybersecurity Networking, Minor":
        "CybersecurityNetworkingMinor",

    "Cybersecurity Systems, Minor":
        "CybersecuritySystemsMinor",

    "Digital Cultures, Minor":
        "DigitalCulturesMinor",

    "Exercise Science, Minor":
        "ExerciseScienceMinor",

    "International Business, Minor":
        "InternationalBusinessMinor",

    "Macroeconomics, Minor":
        "MacroeconomicsMinor",

    "Management, Minor":
        "ManagementMinor",

    "Marketing, Minor":
        "MarketingMinor",

    "Mathematics, Minor":
        "MathematicsMinor",

    "Property, Minor":
        "PropertyMinor",

    "Robotics, Minor":
        "RoboticsMinor",

    "Video Games, Minor":
        "VideoGamesMinor",
}


# =========================================================
# Page constructors
# =========================================================

def get_course_page():
    return {
        "title": "Bachelor of Data Science",
        "category": "course",
        "url": COURSE_URL
    }


def get_subject_page(subject_code):
    return {
        "title": subject_code,
        "category": "subject",
        "url": (
            "https://studenthandbook.westernsydney.edu.au/"
            f"subject/2026/{subject_code}"
        )
    }


def get_minor_page(minor_name):
    minor_slug = MINORS[minor_name]

    return {
        "title": minor_name,
        "category": "minor",
        "url": (
            "https://studenthandbook.westernsydney.edu.au/"
            f"aos/2026/{minor_slug}"
        )
    }

