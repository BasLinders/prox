## Prox Cleanup Process
For more efficient maintenance and runs
* Low risk: fix the dependency drift with pyproject.toml (#5), add prox/_common.py (#4), reorganize the docs (#6).
* The main win: extract the ten tabs into app/tabs/, one tab per commit, running the smoke tests after each. Then do the sidebar, caching and state.
* Then: fold utility/ and components/ into app/, and move ai_payload into prox/ (#2, #3).

### Speed benefits after

**Only the changed tab re-runs**
Right now any widget change in any tab re-runs the whole script, including the other nine tabs. Once each tab is its own render(results) function, we can wrap it in `@st.fragment`, 
so a change inside the Loops tab re-runs only the Loops tab. Tabs with their own controls (Loops, Funnel, Conformance, Segments, Predictive) would respond noticeably faster.

**Hidden tabs don't have to render** 
`st.tabs` builds the content of all ten tabs on every rerun, even the ones the user can't see. With tabs as separate functions, it's easy to switch to navigation that builds only the selected tab.
