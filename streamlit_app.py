import json
import os
from urllib import request, error

import pandas as pd
import streamlit as st

from forecast_inventory import run_pipeline


st.set_page_config(page_title='FMCG Forecast & Reorder MVP', layout='wide')

st.title('FMCG Demand Forecasting & Reorder — Presentation UI')

st.markdown('Simple UI to run the forecasting pipeline and inspect outputs for presentation.')

input_dir = st.sidebar.text_input('Input CSV folder', 'CSVs')
output_dir = st.sidebar.text_input('Output folder', input_dir)
run_button = st.sidebar.button('Run pipeline')

st.sidebar.markdown('---')
st.sidebar.subheader('Grok summary settings')
api_key = st.sidebar.text_input('xAI / Grok API key', type='password', value=os.getenv('XAI_API_KEY', ''))
api_key_source = st.sidebar.radio(
    'Key storage option',
    ['Use sidebar key', 'Use environment variable XAI_API_KEY', 'Use Streamlit secrets'],
    index=1,
)
model_name = st.sidebar.selectbox(
    'Grok model',
    ['grok-4-0709', 'grok-4.20-reasoning', 'grok-4.20-0309-reasoning'],
    index=0,
)
st.sidebar.caption('Do not hardcode the key in the code. Prefer environment variables or Streamlit secrets.')

if run_button:
    try:
        with st.spinner('Running pipeline...'):
            outputs = run_pipeline(input_dir=input_dir, output_dir=output_dir)
        st.success('Pipeline finished successfully')
        st.json(outputs)
    except Exception as e:
        st.error(f'Pipeline failed: {e}')


def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def read_summary_context(output_folder):
    context_parts = []
    summary_files = {
        'forecast.csv': 'Forecast rows and weekly demand shape',
        'reorder_plan.csv': 'Reorder recommendations and constraints',
        'sku_classification.csv': 'SKU segment profiling',
        'stockout_analysis.csv': 'Diwali stockout candidates',
    }
    for file_name, description in summary_files.items():
        path = os.path.join(output_folder, file_name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            context_parts.append(
                f"File: {file_name}\nDescription: {description}\nRows: {len(df)}\nColumns: {list(df.columns)}\nSample:\n{df.head(5).to_csv(index=False)}"
            )
    return "\n\n".join(context_parts)


def get_effective_api_key():
    if api_key_source == 'Use sidebar key' and api_key.strip():
        return api_key.strip()
    if api_key_source == 'Use environment variable XAI_API_KEY':
        return os.getenv('XAI_API_KEY', '').strip()
    if api_key_source == 'Use Streamlit secrets':
        try:
            return st.secrets['XAI_API_KEY'].strip()
        except Exception:
            return ''
    return ''


def grok_summary(prompt, key, model):
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': 'You write concise presentation-ready business summaries.'},
            {'role': 'user', 'content': prompt},
        ],
        'temperature': 0.2,
        'max_tokens': 700,
    }
    data = json.dumps(payload).encode('utf-8')
    req = request.Request(
        'https://api.x.ai/v1/chat/completions',
        data=data,
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {key}',
        },
        method='POST',
    )
    with request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode('utf-8'))
    return result['choices'][0]['message']['content']


def local_summary(output_folder):
    parts = []
    for name in ['forecast.csv', 'reorder_plan.csv', 'sku_classification.csv', 'stockout_analysis.csv']:
        path = os.path.join(output_folder, name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            parts.append(f'{name}: {len(df)} rows, columns = {", ".join(df.columns.astype(str))}')
    return '\n'.join(parts) if parts else 'No output files found yet.'


st.header('Outputs')
files = {
    'Forecast': os.path.join(output_dir, 'forecast.csv'),
    'Reorder Plan': os.path.join(output_dir, 'reorder_plan.csv'),
    'SKU Classification': os.path.join(output_dir, 'sku_classification.csv'),
    'Stockout Analysis': os.path.join(output_dir, 'stockout_analysis.csv'),
}

for title, path in files.items():
    if os.path.exists(path):
        st.subheader(title)
        df = load_csv(path)
        if df is None:
            st.write('Unable to load file — check CSV format.')
            continue
        st.dataframe(df.head(200))
        csv_bytes = df.to_csv(index=False).encode('utf-8')
        st.download_button(label=f'Download {title} CSV', data=csv_bytes, file_name=os.path.basename(path), mime='text/csv')
    else:
        st.info(f'{title} not found at {path}')


st.header('Presentation Summary')
summary_col1, summary_col2 = st.columns(2)

with summary_col1:
    st.subheader('RAG-style implementation summary')
    st.write(
        'This app follows a retrieval-augmented workflow: it retrieves the latest CSV outputs from the pipeline, ' \
        'packages their structure and samples into a prompt, and then optionally asks Grok to produce a concise, ' \
        'judge-friendly summary for the project presentation.'
    )
    st.write(
        'The retrieval step is local and deterministic: the app reads the generated output CSV files, extracts row counts, ' \
        'column names, and small samples, then passes that context to the model.'
    )

with summary_col2:
    st.subheader('Output file summary')
    if os.path.exists(os.path.join(output_dir, 'forecast.csv')):
        forecast_df = pd.read_csv(os.path.join(output_dir, 'forecast.csv'))
        st.metric('Forecast rows', len(forecast_df))
    if os.path.exists(os.path.join(output_dir, 'reorder_plan.csv')):
        reorder_df = pd.read_csv(os.path.join(output_dir, 'reorder_plan.csv'))
        st.metric('Reorder rows', len(reorder_df))
    if os.path.exists(os.path.join(output_dir, 'sku_classification.csv')):
        sku_df = pd.read_csv(os.path.join(output_dir, 'sku_classification.csv'))
        st.metric('SKU classification rows', len(sku_df))
    if os.path.exists(os.path.join(output_dir, 'stockout_analysis.csv')):
        stock_df = pd.read_csv(os.path.join(output_dir, 'stockout_analysis.csv'))
        st.metric('Stockout rows', len(stock_df))


st.subheader('Generate AI summary')
if st.button('Generate summary with Grok'):
    key = get_effective_api_key()
    context = read_summary_context(output_dir)
    prompt = (
        'Create a short presentation summary for an FMCG forecasting and inventory optimization project. '\
        'Mention demand forecasting, reorder planning, SKU classification, and stockout analysis. '\
        'Also summarize what the output CSV files represent. Use the following data context:\n\n' + context
    )
    if not key:
        st.warning('No API key found. Set XAI_API_KEY or paste the key in the sidebar, or add it to Streamlit secrets.')
        st.code('C:\\Users\\vivek\\OneDrive\\Desktop\\cursor projects\\Miccia\\.streamlit\\secrets.toml\nXAI_API_KEY="your_key_here"', language='toml')
        st.session_state['summary_text'] = local_summary(output_dir)
        st.text_area('Local fallback summary', value=st.session_state['summary_text'], height=180)
    else:
        try:
            with st.spinner('Calling Grok...'):
                answer = grok_summary(prompt, key, model_name)
            st.success('Summary generated')
            st.session_state['summary_text'] = answer
            st.text_area('Grok summary', value=answer, height=260)
        except error.HTTPError as exc:
            error_body = exc.read().decode('utf-8', errors='ignore') if hasattr(exc, 'read') else ''
            st.error(f'Grok API error: {exc.code} {exc.reason}')
            if error_body:
                st.code(error_body, language='json')
            st.session_state['summary_text'] = local_summary(output_dir)
            st.text_area('Local fallback summary', value=st.session_state['summary_text'], height=180)
        except Exception as exc:
            st.error(f'Failed to generate summary: {exc}')
            st.session_state['summary_text'] = local_summary(output_dir)
            st.text_area('Local fallback summary', value=st.session_state['summary_text'], height=180)

if 'summary_text' in st.session_state:
    st.download_button(
        'Download summary text',
        data=st.session_state['summary_text'].encode('utf-8'),
        file_name='rag_project_summary.txt',
        mime='text/plain',
    )

st.sidebar.markdown('---')
st.sidebar.markdown('Tips: Use the Run button, then inspect each output and use Download for slides.')
st.sidebar.markdown('Where to put the key: set the XAI_API_KEY environment variable, use the sidebar input, or create `.streamlit/secrets.toml`.')
