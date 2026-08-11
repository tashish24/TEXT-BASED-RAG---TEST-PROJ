import hashlib
import re
import time
from pathlib import Path

import chromadb
import ollama

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options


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


# =========================================================
# Open persistent ChromaDB
# =========================================================

chroma_client = chromadb.PersistentClient(
    path=DATABASE_PATH
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME
)


# =========================================================
# Selenium webpage functions
# =========================================================

def wait_for_page(driver, timeout=30):
    WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located(
            (By.TAG_NAME, "body")
        )
    )

    time.sleep(3)


def expand_all_sections(driver):
    # Repeated passes help when expanding one section
    # reveals additional expandable sections.
    for attempt in range(3):
        expand_elements = driver.find_elements(
            By.XPATH,
            "//*[normalize-space()='Expand all']"
        )

        clicked_count = 0

        for element in expand_elements:
            try:
                if not element.is_displayed():
                    continue

                # Prefer the closest clickable ancestor
                try:
                    click_target = element.find_element(
                        By.XPATH,
                        (
                            "./ancestor-or-self::*"
                            "[self::button or @role='button'][1]"
                        )
                    )
                except Exception:
                    click_target = element

                driver.execute_script(
                    (
                        "arguments[0].scrollIntoView("
                        "{block: 'center'});"
                    ),
                    click_target
                )

                driver.execute_script(
                    "arguments[0].click();",
                    click_target
                )

                clicked_count += 1
                time.sleep(1)

            except Exception:
                continue

        if clicked_count == 0:
            break

    time.sleep(3)


def extract_page_text(driver):
    try:
        main_element = driver.find_element(
            By.TAG_NAME,
            "main"
        )

        main_text = main_element.text.strip()

        if len(main_text) >= 100:
            return main_text

    except Exception:
        pass

    return driver.find_element(
        By.TAG_NAME,
        "body"
    ).text.strip()


def load_single_page(page):
    options = Options()
    options.add_argument("--window-size=1920,1080")

    # Keep Chrome visible because the handbook may not
    # return all content in headless mode.
    driver = webdriver.Chrome(options=options)

    try:
        print(f"\nOpening page: {page['title']}")
        print(f"URL: {page['url']}")

        driver.get(page["url"])
        wait_for_page(driver)

        # Expand course, subject and minor accordions,
        # including requisites and learning outcomes.
        expand_all_sections(driver)

        page_text = extract_page_text(driver)

        if len(page_text) < 100:
            raise ValueError(
                "The webpage did not provide enough readable content."
            )

        print(
            f"Extracted {len(page_text)} characters."
        )

        return page_text

    finally:
        driver.quit()


# =========================================================
# Chunking
# =========================================================

def create_chunks(text):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# =========================================================
# Check whether a page is correctly indexed
# =========================================================

def page_is_indexed(page):
    records = collection.get(
        where={
            "url": page["url"]
        },
        include=["metadatas"]
    )

    if not records["ids"]:
        return False

    metadatas = records["metadatas"]

    current_version = all(
        metadata.get("extraction_version")
        == EXTRACTION_VERSION
        for metadata in metadatas
    )

    if current_version:
        return True

    # Delete only this page's outdated chunks.
    print(
        f"Refreshing outdated content for "
        f"{page['title']}."
    )

    collection.delete(
        where={
            "url": page["url"]
        }
    )

    return False


# =========================================================
# Load and index only the required page
# =========================================================

def ensure_page_is_indexed(page):
    if page_is_indexed(page):
        print(
            f"Using saved content for: {page['title']}"
        )

        return

    print(
        f"No current saved content found for "
        f"{page['title']}."
    )

    page_text = load_single_page(page)
    chunks = create_chunks(page_text)

    print(
        f"Creating {len(chunks)} searchable sections."
    )

    for chunk_number, chunk_text in enumerate(
        chunks,
        start=1
    ):
        embedding_response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=chunk_text
        )

        embedding = embedding_response[
            "embeddings"
        ][0]

        identifier_text = (
            f"{page['url']}:"
            f"{EXTRACTION_VERSION}:"
            f"{chunk_number}"
        )

        record_id = hashlib.sha256(
            identifier_text.encode("utf-8")
        ).hexdigest()

        collection.add(
            ids=[record_id],
            embeddings=[embedding],
            documents=[chunk_text],
            metadatas=[
                {
                    "title": page["title"],
                    "category": page["category"],
                    "url": page["url"],
                    "parent_course": COURSE_URL,
                    "chunk_number": chunk_number,
                    "extraction_version":
                        EXTRACTION_VERSION
                }
            ]
        )

    print(
        f"Saved {page['title']} in ChromaDB."
    )


# =========================================================
# Question detection
# =========================================================

def is_core_list_question(question):
    question_lower = question.lower()

    phrases = (
        "what core",
        "which core",
        "list core",
        "core subjects",
        "core units",
        "core can i choose",
        "core do i need",
        "compulsory subjects",
        "mandatory subjects"
    )

    return any(
        phrase in question_lower
        for phrase in phrases
    )


def is_minor_list_question(question):
    question_lower = question.lower()

    phrases = (
        "what minors",
        "which minors",
        "list minors",
        "list the minors",
        "available minors",
        "recommended minors",
        "minors can i choose",
        "minor options",
        "what minor can i choose",
        "which minor can i choose"
    )

    return any(
        phrase in question_lower
        for phrase in phrases
    )


def find_subject_code(question):
    match = re.search(
        r"\b[A-Z]{4}\s?\d{4}\b",
        question.upper()
    )

    if not match:
        return None

    code = match.group(0).replace(
        " ",
        ""
    )

    if code in ALL_SUBJECT_CODES:
        return code

    return None


def find_minor_name(question):
    question_lower = question.lower()

    for minor_name in MINORS:
        simple_name = minor_name.lower().replace(
            ", minor",
            ""
        )

        if simple_name in question_lower:
            return minor_name

    return None


# =========================================================
# Select the relevant secondary or main page
# =========================================================

def select_target_page(question):
    subject_code = find_subject_code(question)

    if subject_code:
        return get_subject_page(subject_code)

    minor_name = find_minor_name(question)

    if minor_name:
        return get_minor_page(minor_name)

    return get_course_page()


# =========================================================
# Add structured course relationships
# =========================================================

def create_structured_facts(question):
    facts = []

    subject_code = find_subject_code(question)

    if subject_code in CORE_SUBJECTS:
        facts.append(
            f"{subject_code} - "
            f"{CORE_SUBJECTS[subject_code]} is a "
            "compulsory core subject in the Bachelor "
            "of Data Science."
        )

    elif subject_code in ELECTIVE_SUBJECTS:
        facts.append(
            f"{subject_code} is included as an "
            "elective subject, not a compulsory core "
            "subject, in this program configuration."
        )

    minor_name = find_minor_name(question)

    if minor_name:
        facts.append(
            f"{minor_name} is listed as a recommended "
            "minor for the Bachelor of Data Science."
        )

    if not facts:
        return ""

    return (
        "STRUCTURED COURSE FACTS:\n"
        + "\n".join(f"- {fact}" for fact in facts)
        + "\n\n"
    )


# =========================================================
# Retrieve content from one page
# =========================================================

def retrieve_page_content(question, page):
    question_response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=question
    )

    question_embedding = question_response[
        "embeddings"
    ][0]

    matching_records = collection.get(
        where={
            "url": page["url"]
        }
    )

    matching_count = len(
        matching_records["ids"]
    )

    if matching_count == 0:
        return None, []

    # Retrieve every chunk when the page is reasonably small.
    # This prevents a prerequisite section being missed.
    number_of_results = min(
        10,
        matching_count
    )

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=number_of_results,
        where={
            "url": page["url"]
        }
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_sections = []

    for document, metadata in zip(
        documents,
        metadatas
    ):
        context_sections.append(
            f"PAGE: {metadata['title']}\n"
            f"CATEGORY: {metadata['category']}\n"
            f"MAIN COURSE: "
            f"{metadata['parent_course']}\n"
            f"SOURCE: {metadata['url']}\n"
            f"CONTENT:\n{document}"
        )

    context = "\n\n---\n\n".join(
        context_sections
    )

    structured_facts = create_structured_facts(
        question
    )

    return structured_facts + context, metadatas


# =========================================================
# Index only the main course page at startup
# =========================================================

main_course_page = get_course_page()

ensure_page_is_indexed(
    main_course_page
)


# =========================================================
# Question-and-answer loop
# =========================================================

print("\nThe RAG system is ready.")
print("Type 'exit' to stop.")


while True:
    question = input(
        "\nAsk a question about the course: "
    ).strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        print("Please enter a question.")
        continue

    # -----------------------------------------------------
    # Core subject list
    # -----------------------------------------------------

    if is_core_list_question(question):
        print("\nAnswer:")

        print(
            "The Bachelor of Data Science requires "
            "160 credit points of compulsory core subjects:"
        )

        for number, (code, name) in enumerate(
            CORE_SUBJECTS.items(),
            start=1
        ):
            print(
                f"{number}. {code} - {name}"
            )

        print(
            "\nThese are compulsory subjects, "
            "not optional selections."
        )

        print("\nRetrieved sources:")

        print(
            f"- Bachelor of Data Science (course): "
            f"{COURSE_URL}"
        )

        continue

    # -----------------------------------------------------
    # Minor list
    # -----------------------------------------------------

    if is_minor_list_question(question):
        print("\nAnswer:")

        print(
            "The recommended minors listed for the "
            "Bachelor of Data Science are:"
        )

        for number, minor_name in enumerate(
            MINORS.keys(),
            start=1
        ):
            clean_name = minor_name.replace(
                ", Minor",
                ""
            )

            print(
                f"{number}. {clean_name}"
            )

        print("\nRetrieved sources:")

        print(
            f"- Bachelor of Data Science (course): "
            f"{COURSE_URL}"
        )

        continue

    # -----------------------------------------------------
    # Select and lazily load the required page
    # -----------------------------------------------------

    target_page = select_target_page(
        question
    )

    ensure_page_is_indexed(
        target_page
    )

    context, retrieved_metadata = retrieve_page_content(
        question,
        target_page
    )

    if not context:
        print(
            "\nThis information was not found "
            "in the handbook content."
        )

        continue

    # -----------------------------------------------------
    # Generate grounded response
    # -----------------------------------------------------

    answer_response = ollama.chat(
        model=ANSWER_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Western Sydney University "
                    "Bachelor of Data Science course assistant. "
                    "Answer only from the supplied handbook "
                    "content and structured course facts. "
                    "Preserve prerequisite logic such as OR and "
                    "AND exactly. The main course page is the "
                    "primary source. Subject and minor pages are "
                    "secondary sources used only for questions "
                    "about them. Do not use outside knowledge. "
                    "Do not make recommendations. Do not invent "
                    "facts. If the answer is absent, say exactly: "
                    "'This information was not found in the "
                    "handbook content.'"
                )
            },
            {
                "role": "user",
                "content": (
                    f"MAIN COURSE URL:\n{COURSE_URL}\n\n"
                    f"HANDBOOK CONTENT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ],
        options={
            "temperature": 0
        }
    )

    print("\nAnswer:")

    print(
        answer_response["message"]["content"]
    )

    # -----------------------------------------------------
    # Display sources
    # -----------------------------------------------------

    print("\nRetrieved sources:")

    displayed_urls = set()

    for metadata in retrieved_metadata:
        source_url = metadata["url"]

        if source_url not in displayed_urls:
            print(
                f"- {metadata['title']} "
                f"({metadata['category']}): "
                f"{source_url}"
            )

            displayed_urls.add(source_url)