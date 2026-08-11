import ollama

from config import (
    ANSWER_MODEL,
    CORE_SUBJECTS,
    COURSE_URL,
    MINORS,
    get_course_page,
)
from rag_engine import (
    ensure_page_is_indexed,
    is_core_list_question,
    is_minor_list_question,
    retrieve_page_content,
    select_target_page,
)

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
