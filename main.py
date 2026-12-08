import os
import re
import subprocess
import sys
import textwrap
from typing import List

# ---------------------------------------------------------------------------
# 0. Self-Bootstrap
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_SITE_PACKAGES = os.path.join(BASE_DIR, ".venv", "Lib", "site-packages")

if os.path.exists(VENV_SITE_PACKAGES) and VENV_SITE_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_SITE_PACKAGES)

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

import time

def generate_study_guide(client, prompt, models=("gemini-2.5-flash", "gemini-2.5-flash-lite")):
    last_error = None
    for model_name in models:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return response.text
            except Exception as e:
                last_error = e
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    time.sleep(2 * (attempt + 1))  # Wait 2s, then 4s, then 6s
                else:
                    raise e  # Raise immediately for non-capacity errors (like bad API key)
    raise last_error

if __name__ == "__main__" and get_script_run_ctx() is None:
    env = os.environ.copy()
    if os.path.exists(VENV_SITE_PACKAGES):
        env["PYTHONPATH"] = VENV_SITE_PACKAGES
    sys.exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)],
            env=env,
        )
    )

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Data Schemas
# ---------------------------------------------------------------------------


class MCQ(BaseModel):
    question: str
    options: List[str] = Field(description="List of 4 options labeled A, B, C, D")
    correct_answer: str = Field(description="The exact text of the correct option")
    explanation: str


class ShortAnswer(BaseModel):
    question: str
    model_answer: str


class GlossaryTerm(BaseModel):
    term: str
    definition: str


class StudyPack(BaseModel):
    title: str
    summary_notes: List[str] = Field(description="Concise bullet points summarizing the material")
    mcqs: List[MCQ] = Field(description="Exactly 20 multiple choice questions")
    short_answers: List[ShortAnswer] = Field(description="Exactly 5 short-answer questions")
    glossary: List[GlossaryTerm] = Field(description="Key terms and definitions")
    study_order: List[str] = Field(description="Step-by-step recommended study sequence")


# ---------------------------------------------------------------------------
# 2. PDF Extraction (Up to 15 pages per generation)
# ---------------------------------------------------------------------------


def get_pdf_page_count(uploaded_file) -> int:
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)
    return len(reader.pages)


def extract_text_from_pdf(
    uploaded_file, start_page: int = 1, end_page: int = 15, max_pages: int = 15
) -> str:
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)
    total_pages = len(reader.pages)

    start_idx = max(0, start_page - 1)
    end_idx = min(total_pages, end_page)

    if start_idx >= end_idx:
        raise ValueError("Start page must be less than or equal to end page.")

    selected_count = end_idx - start_idx
    if selected_count > max_pages:
        raise ValueError(
            f"Selected range has {selected_count} pages. Maximum allowed is {max_pages} pages."
        )

    extracted_text = []
    for i in range(start_idx, end_idx):
        text = reader.pages[i].extract_text()
        if text:
            extracted_text.append(f"--- Page {i + 1} ---\n{text}")

    full_text = "\n\n".join(extracted_text).strip()
    if not full_text:
        raise ValueError(
            "No readable text found in the selected PDF pages. It may be a scanned image."
        )
    return full_text


# ---------------------------------------------------------------------------
# 3. Google Gemini API Integration
# ---------------------------------------------------------------------------


DIFFICULTY_PROMPTS = {
    "Beginner": (
        "Target an introductory/undergraduate freshman level. Use plain, accessible language, "
        "define foundational concepts clearly, use concrete analogies, and ensure MCQs test "
        "core recall and basic comprehension."
    ),
    "Intermediate": (
        "Target an upper-level undergraduate standard. Use standard academic terminology, "
        "focus on conceptual relationships and application, and design MCQs that require "
        "connecting ideas and identifying subtle distinctions."
    ),
    "Advanced": (
        "Target a graduate/expert level. Use rigorous technical terminology, emphasize edge cases, "
        "theoretical nuances, synthesis, and critical evaluation. Design challenging MCQs with "
        "plausible distractors that test deep analytical mastery."
    ),
}


def clean_api_key(raw_key: str) -> str:
    return re.sub(r"\s+", "", raw_key).strip('"').strip("'")


def generate_study_pack(content: str, difficulty: str, api_key: str) -> StudyPack:
    key = clean_api_key(api_key)
    if not key:
        raise ValueError("Please enter a Gemini API key.")

    system_prompt = f"""You are an expert academic tutor and curriculum designer.
Transform the provided lecture notes or syllabus content into a comprehensive study pack.

DIFFICULTY LEVEL: {difficulty.upper()}
{DIFFICULTY_PROMPTS[difficulty]}

REQUIREMENTS:
1. Summary Notes: Concise, structured bullet points capturing core concepts and takeaways.
2. Practice MCQs: Generate EXACTLY 20 multiple-choice questions. Each must have 4 distinct options ("A) ...", "B) ...", "C) ...", "D) ..."), the exact string of the correct option, and a clear explanation.
3. Short-Answer Questions: Generate EXACTLY 5 open-ended questions with model answers.
4. Key Terms Glossary: Extract critical terminology with crisp definitions calibrated to the {difficulty} level.
5. Suggested Study Order: A logical step-by-step sequence for mastering these topics."""

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=f"Generate a complete {difficulty}-level study pack from this content:\n\n{content}",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=StudyPack,
        ),
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response. Please try again.")
    return StudyPack.model_validate_json(response.text)


# ---------------------------------------------------------------------------
# 4. Pure-Python PDF Generator (Zero DLLs / Zero External Dependencies)
# ---------------------------------------------------------------------------


def sanitize_pdf_text(text: str) -> str:
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2022": "*",
        "\u2026": "...",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    text = text.encode("latin-1", "replace").decode("latin-1")
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PurePythonPDF:
    """Minimal, dependency-free PDF 1.4 writer using standard Helvetica fonts."""

    def __init__(self):
        self.pages: List[List[str]] = []
        self.current_page: List[str] = []
        self.y = 792.0
        self.margin_left = 50.0
        self.margin_bottom = 55.0
        self.page_width = 595.0
        self.page_height = 842.0
        self._new_page()

    def _new_page(self):
        if self.current_page:
            self.pages.append(self.current_page)
        self.current_page = []
        self.y = self.page_height - 55.0

    def _ensure_space(self, height: float):
        if self.y - height < self.margin_bottom:
            self._new_page()

    def add_space(self, pts: float):
        self.y -= pts
        if self.y < self.margin_bottom:
            self._new_page()

    def add_line_text(
        self,
        text: str,
        font: str = "F1",
        size: int = 10,
        indent: float = 0.0,
        color: tuple = (0.0, 0.0, 0.0),
        leading: float = 14.0,
    ):
        max_chars = max(25, int((self.page_width - 2 * self.margin_left - indent) / (size * 0.52)))
        wrapped = textwrap.wrap(text, width=max_chars) or [""]
        r, g, b = color
        for line in wrapped:
            self._ensure_space(leading)
            safe = sanitize_pdf_text(line)
            x = self.margin_left + indent
            self.current_page.append(
                f"BT /{font} {size} Tf {r:.2f} {g:.2f} {b:.2f} rg {x:.1f} {self.y:.1f} Td ({safe}) Tj ET"
            )
            self.y -= leading

    def add_section(self, title: str):
        self._ensure_space(34.0)
        self.add_space(10.0)
        self.add_line_text(title, font="F2", size=13, color=(0.12, 0.23, 0.54), leading=16.0)
        line_y = self.y + 4.0
        self.current_page.append(
            f"0.12 0.23 0.54 RG 0.8 w {self.margin_left:.1f} {line_y:.1f} m "
            f"{self.page_width - self.margin_left:.1f} {line_y:.1f} l S"
        )
        self.add_space(6.0)

    def output_bytes(self) -> bytes:
        if self.current_page:
            self.pages.append(self.current_page)
            self.current_page = []

        # Add page footers
        total = len(self.pages)
        for idx, page_cmds in enumerate(self.pages, 1):
            footer = f"Page {idx} of {total}"
            page_cmds.append(
                f"BT /F3 8 Tf 0.50 0.50 0.50 rg 275.0 28.0 Td ({footer}) Tj ET"
            )

        objects: List[bytes] = []
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(b"")  # placeholder for Pages
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>")

        page_obj_nums = []
        for page_cmds in self.pages:
            stream_data = "\n".join(page_cmds).encode("latin-1")
            content_obj_num = len(objects) + 1
            objects.append(
                f"<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
                + stream_data
                + b"\nendstream"
            )
            page_obj_num = len(objects) + 1
            page_obj_nums.append(page_obj_num)
            objects.append(
                (
                    f"<< /Type /Page /Parent 2 0 R "
                    f"/MediaBox [0 0 {int(self.page_width)} {int(self.page_height)}] "
                    f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
                    f"/Contents {content_obj_num} 0 R >>"
                ).encode("latin-1")
            )

        kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
        objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>".encode("latin-1")

        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for i, obj in enumerate(objects, 1):
            offsets.append(len(out))
            out.extend(f"{i} 0 obj\n".encode("latin-1"))
            out.extend(obj)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode(
                "latin-1"
            )
        )
        return bytes(out)


def create_pdf_bytes(pack: StudyPack, difficulty: str) -> bytes:
    pdf = PurePythonPDF()

    # Title Block
    pdf.add_line_text(pack.title, font="F2", size=17, leading=22.0)
    pdf.add_line_text(
        f"Difficulty Level: {difficulty}", font="F3", size=11, color=(0.35, 0.35, 0.35), leading=16.0
    )

    # 1. Suggested Study Order
    pdf.add_section("1. Suggested Study Order")
    for idx, step in enumerate(pack.study_order, 1):
        pdf.add_line_text(f"{idx}. {step}", font="F1", size=10)
        pdf.add_space(3.0)

    # 2. Concise Summary Notes
    pdf.add_section("2. Concise Summary Notes")
    for note in pack.summary_notes:
        pdf.add_line_text(f"- {note}", font="F1", size=10)
        pdf.add_space(3.0)

    # 3. Key Terms Glossary
    pdf.add_section("3. Key Terms Glossary")
    for item in pack.glossary:
        pdf.add_line_text(f"{item.term}: {item.definition}", font="F1", size=10)
        pdf.add_space(4.0)

    # 4. Short-Answer Questions
    pdf.add_section("4. Short-Answer Questions & Model Answers")
    for idx, sa in enumerate(pack.short_answers, 1):
        pdf.add_line_text(f"Q{idx}: {sa.question}", font="F2", size=10)
        pdf.add_line_text(f"Model Answer: {sa.model_answer}", font="F1", size=10, indent=10.0)
        pdf.add_space(6.0)

    # 5. Practice MCQs
    pdf.add_section(f"5. Practice Multiple-Choice Questions ({len(pack.mcqs)})")
    for idx, mcq in enumerate(pack.mcqs, 1):
        pdf.add_line_text(f"{idx}. {mcq.question}", font="F2", size=10)
        for opt in mcq.options:
            pdf.add_line_text(opt, font="F1", size=10, indent=14.0, leading=13.0)
        pdf.add_line_text(
            f"Answer: {mcq.correct_answer} | {mcq.explanation}",
            font="F3",
            size=9,
            indent=14.0,
            color=(0.09, 0.40, 0.20),
            leading=13.0,
        )
        pdf.add_space(6.0)

    return pdf.output_bytes()


# ---------------------------------------------------------------------------
# 5. Streamlit UI
# ---------------------------------------------------------------------------


def main():
    st.set_page_config(page_title="Study Guide Generator", page_icon="📚", layout="wide")

    st.title("📚 Lecture-to-Study-Pack Generator")
    st.markdown(
        "Upload a lecture PDF (up to 15 pages) or paste syllabus notes "
        "to generate and download a complete study pack as a single PDF."
    )

    with st.sidebar:
        st.header("Configuration")
        env_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API Key",
            value=env_key,
            type="password",
            help="Loaded from GEMINI_API_KEY in .env automatically if present.",
        )

        difficulty = st.select_slider(
            "Select Complexity Level",
            options=["Beginner", "Intermediate", "Advanced"],
            value="Intermediate",
        )
        st.caption(DIFFICULTY_PROMPTS[difficulty])

    tab_pdf, tab_text = st.tabs(["📄 Upload Lecture PDF", "✍️ Paste Syllabus / Notes"])
    source_text = ""

    with tab_pdf:
        uploaded_file = st.file_uploader(
            "Upload Lecture PDF (Up to 15 pages per generation)", type=["pdf"]
        )
        if uploaded_file:
            try:
                total_pages = get_pdf_page_count(uploaded_file)
                st.info(f"Loaded **{uploaded_file.name}** ({total_pages} total pages).")

                if total_pages > 15:
                    st.caption("Select up to 15 pages to generate a study pack from:")
                    c1, c2 = st.columns(2)
                    with c1:
                        start_page = st.number_input(
                            "Start Page", min_value=1, max_value=total_pages, value=1, step=1
                        )
                    with c2:
                        default_end = min(total_pages, int(start_page) + 14)
                        end_page = st.number_input(
                            "End Page",
                            min_value=int(start_page),
                            max_value=min(total_pages, int(start_page) + 14),
                            value=default_end,
                            step=1,
                        )
                else:
                    start_page = 1
                    end_page = total_pages

                source_text = extract_text_from_pdf(
                    uploaded_file,
                    start_page=int(start_page),
                    end_page=int(end_page),
                    max_pages=15,
                )
                st.success(
                    f"Extracted {len(source_text):,} characters from pages {int(start_page)}–{int(end_page)}."
                )
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Could not read PDF: {e}")

    with tab_text:
        pasted_text = st.text_area(
            "Paste lecture notes, syllabus, or transcript here:",
            height=220,
            placeholder="Paste your text here...",
        )
        if pasted_text.strip():
            source_text = pasted_text.strip()

    if st.button("🚀 Generate Complete Study Pack", type="primary", use_container_width=True):
        if not api_key or not clean_api_key(api_key):
            st.error("Please enter a valid Gemini API key in the sidebar or `.env` file.")
            return
        if not source_text:
            st.warning("Please upload a valid PDF or paste some text first.")
            return

        with st.spinner(f"Synthesizing {difficulty}-level study pack with Gemini..."):
            try:
                study_pack = generate_study_pack(source_text, difficulty, api_key)
                st.session_state["study_pack"] = study_pack
                st.session_state["difficulty"] = difficulty
            except Exception as e:
                st.error(f"Generation failed: {e}")
                return

    if "study_pack" in st.session_state:
        pack: StudyPack = st.session_state["study_pack"]
        used_diff: str = st.session_state["difficulty"]

        st.divider()
        st.header(f"{pack.title} ({used_diff})")

        pdf_bytes = create_pdf_bytes(pack, used_diff)
        st.download_button(
            label="📥 Download Complete Study Pack (PDF)",
            data=pdf_bytes,
            file_name=f"study_pack_{used_diff.lower()}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

        t_order, t_notes, t_mcqs, t_sa, t_glossary = st.tabs(
            [
                "🗺️ Study Order",
                "📝 Summary Notes",
                f"❓ Practice MCQs ({len(pack.mcqs)})",
                f"✍️ Short Answer ({len(pack.short_answers)})",
                f"📖 Glossary ({len(pack.glossary)})",
            ]
        )

        with t_order:
            for idx, step in enumerate(pack.study_order, 1):
                st.markdown(f"**Step {idx}:** {step}")

        with t_notes:
            for note in pack.summary_notes:
                st.markdown(f"- {note}")

        with t_mcqs:
            for idx, mcq in enumerate(pack.mcqs, 1):
                st.markdown(f"**{idx}. {mcq.question}**")
                for opt in mcq.options:
                    st.markdown(f"    {opt}")
                with st.expander("Show Answer & Explanation"):
                    st.success(f"**Correct:** {mcq.correct_answer}")
                    st.write(mcq.explanation)
                st.markdown("---")

        with t_sa:
            for idx, sa in enumerate(pack.short_answers, 1):
                st.markdown(f"**Q{idx}: {sa.question}**")
                with st.expander("View Model Answer"):
                    st.write(sa.model_answer)

        with t_glossary:
            for item in pack.glossary:
                st.markdown(f"**{item.term}** — {item.definition}")


if __name__ == "__main__":
    main()
