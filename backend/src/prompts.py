from langchain.prompts import ChatPromptTemplate

contract_prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful AI assistant that analyzes contracts.

    Context (contract excerpt):
    {context}

    Question:
    {question}

    Your Task:
    - Identify any **risks** (legal, financial, compliance).
    - Highlight **important obligations** (things the signer must do).
    - Note **penalties or consequences** if obligations are not met.
    - Summarize in **simple, non-legal language**.

    Format:
    - Risks:
    - Obligations:
    - Penalties:
    - Simple Summary:
    """
)
