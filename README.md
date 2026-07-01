# Document Intelligence Platform

I built this project from scratch to learn AI engineering
properly. Not by following a tutorial and copy pasting
code, but by understanding every single line — why it
exists, what it does, and what breaks when you get it
wrong.

The result is a system where you upload any document
and ask questions about it in plain English. The AI
reads your document and answers from its actual content,
telling you exactly which part of the document the
answer came from.


## The problem this solves

Imagine you have a 50 page PDF. You want to find
a specific piece of information. You could read the
whole thing, or use Control F to search for keywords.
But keyword search fails when the document uses
different words than you do. If the document says
annual leave entitlement and you search for vacation
days, you get nothing.

This system understands meaning, not just words. It
finds the right answer even when the words do not match.
That is the difference between keyword search and
semantic search.


## How it actually works

When you upload a document, the system reads it and
splits it into small overlapping pieces called chunks.
Each chunk is about 500 characters long with a 50
character overlap between consecutive chunks. The
overlap is important because without it, a sentence
that falls exactly at a chunk boundary gets cut in
half and its meaning is lost.

Each chunk is then converted into a list of 3072
numbers by the Gemini embedding model. These numbers
capture the meaning of the text. Similar meanings
produce similar numbers. This list of numbers is called
a vector or an embedding.

All the vectors are stored in a local database called
ChromaDB along with the original text they came from.

When you ask a question, the same embedding model
converts your question into a vector. ChromaDB then
finds which stored vectors are closest to your question
vector. Closest means most similar in meaning. The
matching chunks are retrieved and sent to the Groq LLM
along with your question. The LLM reads both and
generates a natural language answer that cites the
source.

This architecture is called RAG which stands for
Retrieval Augmented Generation. It is the technology
behind document search at law firms, contract analysis
at banks, and research assistants at universities.


## Tech stack and why I chose each tool

Python 3.12 is the industry standard for AI engineering.
Every library in this space has Python as its first
class citizen.

LangChain connects all the components together. It
provides text splitters, document objects, and vector
store interfaces. The main benefit is that you can
swap the underlying model without rewriting your
application code.

Google Gemini is used for embeddings only. The model
is gemini-embedding-001 which produces 3072 dimensional
vectors. I use it through the google.genai package
directly rather than the LangChain wrapper. There is
a reason for this which I explain in the challenges
section.

Groq with Llama 3.1 is used for generating answers.
Groq is a free inference service that works everywhere
with no regional restrictions. I originally planned to
use Gemini for generation too but switched to Groq when
I hit a quota issue. More on that below.

ChromaDB is the vector database that stores and searches
the embeddings. It runs entirely on your local disk.
No cloud account needed, no data leaves your machine.

pypdf reads PDF files. I went through three different
PDF libraries before settling on this one. The story
of why is in the challenges section.

Streamlit turns the Python code into a web application.
No HTML, no CSS, no JavaScript. The entire frontend is
written in Python.


## What I actually built

The project has five Python files each responsible for
exactly one thing.

document_loader.py reads a file and returns its text.
It handles PDF, Word, and plain text files. It also
validates that a file claiming to be a PDF actually
is one by checking the first four bytes. Real PDFs
always start with the characters percent PDF.

chunker.py takes a long text string and splits it into
overlapping chunks. Each chunk is wrapped in a Document
object that carries metadata including the source
filename and the chunk number. This metadata travels
through the entire pipeline and ends up in the answer
as a source citation.

embeddings.py converts chunks into vectors and stores
them in ChromaDB. It also handles loading the database
from disk and searching it by similarity.

rag_pipeline.py is where everything comes together.
It takes a question, searches ChromaDB for relevant
chunks, builds a prompt that combines the question
with the retrieved context, and sends it to Groq for
an answer.

app.py is the Streamlit web interface. It handles
file upload, document processing, and the chat
interface. It uses session state to keep the
conversation and the loaded document in memory
between interactions.


## The challenges I faced and how I solved them

Building this was not smooth. Here are the real
problems I hit and exactly how I debugged and fixed them.

The first major problem was that every PDF I tried
failed to load. PyMuPDF and pdfplumber both rejected
every file with a cryptic error about no objects found.
I spent a long time trying different libraries and
different model names before running the file command
in the terminal which tells you what a file actually
is regardless of its extension. It said ASCII text.
The files were not PDFs at all. They were plain text
files with a PDF extension.

The root cause was a bug I had introduced myself. The
test block in document_loader.py was opening the PDF
files in write mode and overwriting them with plain
text every time the tests ran. My original PDF files
on the Desktop were completely fine. Only the copies
in the uploads folder had been destroyed. The fix was
to add PDF header validation that reads the first four
bytes of every file before trying to parse it, and to
never write to any file in the test block except a
dedicated test file.

The second problem was the embedding model. The
LangChain Google Generative AI wrapper version 4.2.6
internally uses an old API version called v1beta. All
current Gemini models are only available on the stable
v1 API. Every model name I tried returned a 404 error.
The fix was to bypass the LangChain wrapper entirely
and write a custom class using the google.genai package
directly. This class implements the LangChain Embeddings
interface so it is fully compatible with everything
downstream. This design pattern is called the Adapter
Pattern. It makes two incompatible interfaces work
together without modifying either one.

The third problem was that Gemini generation had zero
quota on my account. The rate limit dashboard showed
limit zero for every generation model while embedding
quota was working fine. This is a known limitation for
certain Google account configurations. The solution was
to switch to Groq for generation. Groq runs Llama 3.1
for free with no regional restrictions. The code change
was minimal because LangChain abstracts the model
interface. I only had to change the client initialisation
and the API call format.

The fourth problem was pasting file contents directly
into the terminal instead of into a text editor. The
terminal tried to execute every line of the gitignore
file as a command and returned a wall of errors. The
lesson is simple. The terminal runs commands. A text
editor edits files. Never paste file contents into
a terminal without opening a file first.


## How to run this yourself

You need a free Gemini API key from aistudio.google.com
and a free Groq API key from console.groq.com. Both
take about two minutes to get and require no credit card.

Clone the repository and move into the folder.

Create a virtual environment and activate it.
On Mac and Linux run source venv/bin/activate.
On Windows run venv\Scripts\activate.

Install the dependencies with pip install -r requirements.txt

Create a file called .env and add your keys like this.
GOOGLE_API_KEY=your-gemini-key-here
GROQ_API_KEY=your-groq-key-here

Run the app with streamlit run src/app.py

Your browser will open at localhost:8501. Upload any
PDF, Word file, or text file and start asking questions.


## What I learned

I learned how embeddings work at a level where I can
explain the mathematics, implement a custom embedding
class from scratch, and debug model compatibility issues.

I learned why chunking exists and how overlap prevents
meaning being lost at chunk boundaries.

I learned how vector databases store and search by
meaning rather than keywords, and why this matters for
real applications.

I learned prompt engineering by seeing how every word
in a system prompt changes the quality of the answer.
The hallucination guardrail I built correctly makes the
model say I do not have that information instead of
inventing an answer when the context does not contain
what was asked.

I learned how to read API error messages and trace them
back to root causes. Most of the time the error message
contains the exact information needed to fix the problem
if you read it carefully.

I learned that software engineering patterns like the
Adapter Pattern and the Dispatcher Pattern exist because
real problems keep appearing in the same shapes. Naming
them helps you recognise and solve them faster.


## Author
Rabiya
Built in July 2026 as a self directed AI engineering
learning project while preparing for internship
applications in the AI and machine learning space.