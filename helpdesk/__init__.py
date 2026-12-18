"""Campus Student Help Desk: a document-grounded RAG assistant."""


def ask(question):
    """Lazy re-export so importing the package stays cheap."""
    from helpdesk.pipeline import ask as _ask
    return _ask(question)


__all__ = ["ask"]
