## Prox Cleanup Process
For more efficient maintenance and runs
* Low risk: fix the dependency drift with pyproject.toml (#5), add prox/_common.py (#4), reorganize the docs (#6).
* The main win: extract the ten tabs into app/tabs/, one tab per commit, running the smoke tests after each. Then do the sidebar, caching and state.
* Then: fold utility/ and components/ into app/, and move ai_payload into prox/ (#2, #3).

### Speed benefits after

*Corrected during step 2: the results area is already one `@st.fragment`, and the tabs are not lazy.*

**Only the changed tab re-runs**
A widget change inside the results area already re-runs only that fragment (the run summary, all ten tabs, the AI conclusion and the PDF builder), not the sidebar or data loading. Wrapping each tab's `render()` in its own `@st.fragment` would narrow that to the one tab. Tabs with their own controls (Loops, Funnel, Conformance, Segments, Predictive) would respond faster.

**Hidden tabs don't have to render**
All ten tabs run on every rerun. `on_change="rerun"` only makes Streamlit track the selected tab; a hidden tab's code is skipped only when it's wrapped in `if tab.open:`. That check is now one line per tab in `app/results.py`. Careful: Streamlit drops the state of widgets that don't render in a run, so the Funnel and Loops settings (which the run summary's save and the presets read) would need to be kept in session state first.
