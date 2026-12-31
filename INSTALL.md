# TextPredict AI — Nebula + Nexus UI update

This package is a replacement for the UI layer of your existing TextPredict-AI project. It contains the complete updated eight-page app, stylesheet and Streamlit theme. It does not replace your dataset, models, benchmark CSVs or feedback.

## Install (Windows / VS Code)

1. Stop Streamlit with Ctrl+C in your existing VS Code terminal.
2. Back up your original app.py, assets/style.css and .streamlit/config.toml.
3. Extract this ZIP. Copy the contents, not the outer folder, into the existing TextPredict-AI project directory. Allow replacement of app.py, assets/style.css and .streamlit/config.toml only. The existing src, data, notebooks and outputs must remain in place.
4. Open the original TextPredict-AI folder in VS Code. Activate your existing virtual environment if needed:
   ` .\venv\Scripts\Activate.ps1 `
5. If required packages are missing, run:
   `python -m pip install "streamlit>=1.35" pandas plotly rapidfuzz`
6. Run:
   `python -m streamlit run app.py`
7. Open http://localhost:8501 and refresh (Ctrl+F5).

## Expected project structure

    TextPredict-AI/
      .streamlit/config.toml   (replacement)
      assets/style.css         (replacement)
      app.py                   (replacement)
      src/                     (keep existing)
        autocomplete.py
        autocorrect.py
        feedback.py
        preprocessing.py
        evaluation.py
      data/processed/          (keep existing)
        cleaned_text.csv
        word_frequency.csv
        vocabulary.json
      outputs/                 (keep existing)
        evaluation_results.csv
        evaluation_details.csv
        wordcloud.png
        eda_summary.csv
        user_feedback.csv
      requirements.txt         (keep existing)

If processed files are missing, run `python src/preprocessing.py`.
If the evaluation report is missing, run `python src/evaluation.py`.

## Test all eight pages

- Overview: verify corpus counts and charts.
- Autocomplete: type pro, press Enter, select an algorithm, click a suggestion, review the selected word and optionally submit feedback.
- Autocorrect: type recieve and compare methods. In Sentence editor, enter a sentence and click Correct sentence.
- Next Word Prediction: enter I want and click a candidate, then Append selected word.
- Dataset Analytics: change the word-count slider, filter vocabulary and download a CSV.
- Algorithm Evaluation: select a task, view benchmark metrics and download reports.
- User Feedback: verify new records appear after consenting to feedback. Your own test feedback is not actual customer feedback.
- About Project: verify your project information and technology stack.

## Notes
- Streamlit text widgets update on Enter or blur, not every keystroke.
- The interface is an original Nebula + Nexus-inspired design. No real-world accuracy, feedback or latency values are hard-coded.
- Feedback continues to use the original local CSV implementation. Do not publish raw user feedback; keep outputs/user_feedback.csv in .gitignore.
- The project uses the Brown Corpus as a replacement for the originally linked dataset; confirm this is acceptable to your mentor.
- CSS uses Streamlit's component selectors; small layout differences across installed versions are possible.
- The app is designed against the module APIs supplied in our earlier conversation; if you have modified your modules, the interfaces may need adjustment.
