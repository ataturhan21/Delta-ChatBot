# What is proven

Each claim this project makes, with its proof. The tests are in [`tests/`](https://github.com/ataturhan21/Delta-ChatBot/tree/main/tests), and [GitHub Actions](https://github.com/ataturhan21/Delta-ChatBot/actions/workflows/regression.yml) runs them with fake provider clients.

There is no live demo: each answer needs an OpenAI or Hugging Face key, and that use costs money or has limits.

| Claim | Proof | State |
| --- | --- | --- |
| A fresh clone starts with 1 command, and the page opens without a key | `./start.sh --check`; the `start` job in GitHub Actions repeats it | proven |
| PDF and text files are read together, and temporary files are removed | `test_documents.py`: `test_mixed_pdf_and_text_uploads_are_loaded_and_temp_cleaned` | proven |
| Text files are read | `test_documents.py`: `test_text_uploads_are_loaded` | proven |
| Files without text and other file types give a clear error | `test_documents.py`: `test_uploads_without_text_raise_a_clear_error`, `test_unsupported_formats_are_rejected` | proven |
| Source passages are shown as they are, not as page code | `test_documents.py`: `test_source_passages_are_shown_literally` | proven |
| Keys are not written to environment variables | `test_session_isolation.py`: `test_validation_never_changes_process_credentials`, `test_llm_credentials_are_bound_to_each_client` | proven |
| Each set of documents has its own collection | `test_session_isolation.py`: `test_each_document_set_uses_a_separate_collection` | proven |
| Changing the model, key or files clears the conversation | `test_session_isolation.py`: `test_reset_clears_chain_and_displayed_history` | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| The app answers questions about a real document | A recorded run with a real OpenAI or Hugging Face key | not proven |
| The answers are correct | A list of questions with known answers, and a measurement | not proven |
| The models in the sidebar still exist at their providers | A check against both providers | not proven |
