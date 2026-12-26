# RAG over agentic coding tools' md files

Coding tools such as Cursor and Kiro keep instructions and specs in md files.
This app gathers them into one knowledge layer you can ask questions about.

## Run
1. `pip install -r requirements.txt`
2. Create `.env` with `COHERE_API_KEY=...` and `PINECONE_API_KEY=...`
3. Put the md files in `kiro-steering/` and `cursor-rules/`
4. `python prepare.py` (indexes the files in Pinecone)
5. `python extract.py` (creates `extracted_data.json`)
6. `python app.py` and open the address it prints

Run steps 4 and 5 again when the md files change.

## Example questions
Semantic search: "How do I install the system?", "What is the main color of the design?"

Structured data: "List all the technical decisions", "What is the latest RTL guideline?",
"What was marked as sensitive in the last week?"

## Workflow
![Workflow](flow.png)

## Design notes
- **Splitting into steps:** each step does one job and ends with an event that names what happens next.
- **Does a step need an LLM?** No. `validate` and `search` don't call one.
- **Is State needed?** Yes: the original question and whether a retry already happened.
- **Event or State?** What only the next step needs goes in the event; what several steps need goes in State.

## Limitations
- Times come from each file's last-modified date; copying or cloning files resets it.
- Changes to the files are picked up only when `prepare.py` and `extract.py` run again.