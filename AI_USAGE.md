# AI Usage Disclosure

**In compliance with ISEF 2026 Artificial Intelligence Rules**

## AI Tools Used

This project used **AI coding assistants** (Gemini/Antigravity) as development tools during the creation of analysis scripts. AI was used in a supportive role to accelerate code development, not to replace the researcher's understanding or original work.

## What Was AI-Assisted

| File | AI Role | Student Contribution |
|------|---------|---------------------|
| `bbh_merger.par` | AI assisted with structuring the parameter file | Student designed the simulation physics: grid resolution, BH parameters, gauge conditions, wave extraction radii based on NR literature |
| `analyze_waveform.py` | AI assisted with code scaffolding and implementation | Student specified the analysis pipeline design: FFI method, merger detection, energy computation, Psi4-to-strain conversion |
| `visualize_gw.py` | AI assisted with plot generation code | Student defined which plots to generate, visualization layout, and scientific labeling |
| `statistical_analysis.py` | AI assisted with code implementation | Student designed the convergence testing methodology, statistical tests, and validation approach |
| `README.md` | AI assisted with formatting and structure | Student provided all scientific content, methodology descriptions, and parameter explanations |
| `mayawaves_analysis/*.py` | **Not AI-generated** | Scripts written independently using the MAYAWAVES library for analyzing University of Texas GW catalog data |

## What Was NOT AI-Generated

- **Research question and methodology** -- The choice to study BBH mergers, the simulation design, and the analysis approach are entirely the student's original work
- **MAYAWAVES analysis scripts** -- The 5 scripts in `mayawaves_analysis/` were developed independently
- **Scientific understanding** -- All physics explanations (BSSN formulation, gauge conditions, wave extraction, convergence testing) reflect the student's understanding from studying numerical relativity literature
- **Data interpretation** -- All analysis of results and scientific conclusions are the student's own

## AI Interaction Summary

AI was used as a **coding assistant** in the following ways:

1. **Code scaffolding** -- Generating initial Python script structure from student-specified requirements
2. **Syntax and debugging** -- Fixing encoding issues and ensuring cross-platform compatibility
3. **Documentation** -- Formatting README sections (scientific content provided by student)
4. **File management** -- Git operations and repository setup

## Prompt Log

A detailed prompt log of AI interactions is maintained separately in the student's research logbook, documenting:
- Questions asked of the AI tool
- Responses received
- How AI output was modified, verified, or incorporated

## Statement

All AI-generated code was reviewed, understood, and validated by the student researcher. The AI served as a development tool, similar to using an IDE with code completion, and did not replace the student's critical thinking, scientific reasoning, or original research contributions.
