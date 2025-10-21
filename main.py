from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.tools import tool
from langchain.agents import create_agent
import json
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.title('Unit Testing Agent')
parser = JsonOutputParser()
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)


@tool
def generate_testcases(code: str, description: str) -> str:
    """Generate test cases for the given code and description. Returns a JSON string of test case dictionaries."""
    test_cases_prompt = PromptTemplate(
        template="""
This is the code: {code} and description of code: {description}.
Generate only 5 test cases in json format with the following structure:
[{{"input": {{}}, "expected_output": value}}, ...]
""",
        input_variables=['code','description']
    )
    
    chain = test_cases_prompt | model | parser
    raw = chain.invoke({'code': code, 'description': description})
    
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = raw
    else:
        parsed = raw

    if isinstance(parsed, dict):
        for key in ("test_cases", "cases", "results"):
            if key in parsed and isinstance(parsed[key], list):
                parsed = parsed[key]
                break
        else:
            if ("input" in parsed) and ("expected" in parsed or "expected_output" in parsed):
                parsed = [parsed]

    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except Exception:
            pass

    if not isinstance(parsed, list):
        return json.dumps([])

    return json.dumps(parsed)


@tool
def run_test_cases(code: str, test_cases_json: str) -> str:
    """
    Execute the given Python code against test cases and return results.
    
    Args:
        code: The Python function code as a string
        test_cases_json: JSON string of test cases list
    
    Returns:
        JSON string of test results
    """
    try:
        test_cases = json.loads(test_cases_json)
    except Exception:
        test_cases = test_cases_json

    if isinstance(test_cases, dict):
        for key in ("test_cases", "cases", "results"):
            if key in test_cases and isinstance(test_cases[key], list):
                test_cases = test_cases[key]
                break
        else:
            if ("input" in test_cases) and ("expected" in test_cases or "expected_output" in test_cases):
                test_cases = [test_cases]

    if not isinstance(test_cases, list):
        return json.dumps([{"error": "test_cases must be a list of case dicts"}])

    namespace = {}
    try:
        exec(code, namespace)
    except Exception as e:
        return json.dumps([{"error": f"Error executing code: {e}"}])

    func_name = next((name for name, obj in namespace.items() if not name.startswith("__") and callable(obj)), None)
    if not func_name:
        return json.dumps([{"error": "No callable function found in code."}])

    func = namespace[func_name]
    results = []

    for case in test_cases:
        inputs = case.get("input", case.get("inputs", {}))
        expected = case.get("expected_output", case.get("expected"))

        try:
            if isinstance(inputs, dict):
                actual = func(**inputs)
            elif isinstance(inputs, (list, tuple)):
                actual = func(*inputs)
            else:
                actual = func(inputs)
            passed = actual == expected
        except Exception as e:
            actual = str(e)
            passed = False

        results.append({
            "input": inputs,
            "expected": expected,
            "actual": actual,
            "passed": passed
        })

    return json.dumps(results)


@tool
def generate_reports(test_results_json: str) -> str:
    """Generate a comprehensive report based on test case results. Don't add date and version"""
    try:
        results = json.loads(test_results_json)
    except Exception:
        results = test_results_json
    
    summary = model.invoke(f"Generate a detailed summary report based on these test case results: {results}")
    return summary.content


tools = [generate_testcases, run_test_cases, generate_reports]
agent_executor = create_agent(model, tools)

code = st.text_area(label='Paste Code Here', height=200)
description = st.text_input(label='Enter Code Description')

if st.button('Execute'):
    if not code or not description:
        st.error('Please enter both code and description')
    else:
        with st.spinner('Agent is working...'):
            try:
                result = agent_executor.invoke({
                    "messages": [
                        ("user", f"""Please test this code step by step:
                    
Code: 
{code}

Description: {description}

Follow these steps:
1. First, use generate_testcases tool with the code and description
2. Then, use run_test_cases tool with the code and the generated test cases
3. Finally, use generate_reports tool with the test results

Provide a comprehensive final report.""")
                    ]
                })
                
                st.success('Testing completed!')
                st.write('### Agent Output:')
                if result and 'messages' in result:
                    final_message = result['messages'][-1]
                    st.write(final_message.content if hasattr(final_message, 'content') else str(final_message))
                else:
                    st.write(result)
                
            except Exception as e:
                st.error(f'Error occurred: {str(e)}')
                st.write('Full error:', e)