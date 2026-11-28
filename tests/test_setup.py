import importlib


def test_required_application_modules_are_importable():

    for module_name in (

        "flask",

        "langchain",

        "langchain_community",

        "langchain_groq",

        "chromadb",

        "sentence_transformers"

    ):

        assert importlib.import_module(
            module_name
        ) is not None


def test_project_modules_are_importable():

    for module_name in (

        "rag.loader",

        "rag.embedder",

        "rag.chain",

        "app"

    ):

        assert importlib.import_module(
            module_name
        ) is not None