import hashlib
import re
import time

import chromadb
import ollama

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from config import (
    ALL_SUBJECT_CODES,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    CORE_SUBJECTS,
    COURSE_URL,
    DATABASE_PATH,
    ELECTIVE_SUBJECTS,
    EMBEDDING_MODEL,
    EXTRACTION_VERSION,
    MINORS,
    get_course_page,
    get_minor_page,
    get_subject_page,
)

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

