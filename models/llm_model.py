"""
LLM models for zero-shot climate forecasting.
Supports GPT-4o, Claude 3.5, and Gemini 2.0.
"""

import numpy as np
import pandas as pd
import os
import json
import time
from typing import Optional


def format_data_for_llm(data, n_days=30):
    """
    Format time series data for LLM prompt.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data
    n_days : int
        Number of recent days to include in prompt
    
    Returns:
    --------
    str
        Formatted string representation of data
    """
    recent_data = data.tail(n_days)
    
    lines = []
    for _, row in recent_data.iterrows():
        lines.append(
            f"Date: {row['date']}, Temperature: {row['temperature']:.2f}°C, "
            f"Humidity: {row['humidity']:.2f}%, Pressure: {row['pressure']:.2f} hPa"
        )
    
    return "\n".join(lines)


def create_forecast_prompt(data_str, horizon=30):
    """
    Create prompt for LLM forecasting.
    
    Parameters:
    -----------
    data_str : str
        Formatted data string
    horizon : int
        Number of days to forecast
    
    Returns:
    --------
    str
        Complete prompt for LLM
    """
    prompt = f"""You are a climate forecasting expert. Given the following historical climate data for Almaty, Kazakhstan, predict the average daily temperature for the next {horizon} days.

Historical Data:
{data_str}

Please provide your temperature forecasts for the next {horizon} days as a JSON array of numbers, where each number represents the predicted temperature in Celsius for one day. Format your response as a valid JSON array only, without any additional text or explanation.

Example format: [15.2, 16.1, 17.3, ...]
"""
    return prompt


def call_openai_gpt4o(prompt, api_key: Optional[str] = None):
    """Call OpenAI GPT-4o API."""
    try:
        from openai import OpenAI
        
        api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        client = OpenAI(api_key=api_key)
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a climate forecasting expert. Always respond with valid JSON arrays."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=500
        )
        
        content = response.choices[0].message.content.strip()
        
        # Extract JSON array from response
        if content.startswith('[') and content.endswith(']'):
            return json.loads(content)
        else:
            # Try to extract JSON from markdown code blocks
            if '```' in content:
                json_str = content.split('```')[1].replace('json', '').strip()
                if json_str.startswith('['):
                    return json.loads(json_str)
        
        # Fallback: try to parse as JSON anyway
        return json.loads(content)
    
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return None


def call_anthropic_claude(prompt, api_key: Optional[str] = None):
    """Call Anthropic Claude 3.5 API."""
    try:
        import anthropic
        
        api_key = api_key or os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("Anthropic API key not found. Set ANTHROPIC_API_KEY environment variable.")
        
        client = anthropic.Anthropic(api_key=api_key)
        
        response = client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=500,
            temperature=0.3,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        content = response.content[0].text.strip()
        
        # Extract JSON array from response
        if content.startswith('[') and content.endswith(']'):
            return json.loads(content)
        else:
            # Try to extract JSON from markdown code blocks
            if '```' in content:
                json_str = content.split('```')[1].replace('json', '').strip()
                if json_str.startswith('['):
                    return json.loads(json_str)
        
        # Fallback: try to parse as JSON anyway
        return json.loads(content)
    
    except Exception as e:
        print(f"Error calling Anthropic API: {e}")
        return None


def call_google_gemini(prompt, api_key: Optional[str] = None):
    """Call Google Gemini 2.0 API."""
    try:
        import google.generativeai as genai
        
        api_key = api_key or os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("Google API key not found. Set GOOGLE_API_KEY environment variable.")
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 500,
            }
        )
        
        content = response.text.strip()
        
        # Extract JSON array from response
        if content.startswith('[') and content.endswith(']'):
            return json.loads(content)
        else:
            # Try to extract JSON from markdown code blocks
            if '```' in content:
                json_str = content.split('```')[1].replace('json', '').strip()
                if json_str.startswith('['):
                    return json.loads(json_str)
        
        # Fallback: try to parse as JSON anyway
        return json.loads(content)
    
    except Exception as e:
        print(f"Error calling Google API: {e}")
        return None


def predict(data, horizon=30, target_col='temperature', model_name='gpt-4o', n_days=30):
    """
    Make predictions using LLM models (zero-shot).
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data with date and target column
    horizon : int
        Number of days to forecast
    target_col : str
        Column name to forecast (default: 'temperature')
    model_name : str
        LLM model name: 'gpt-4o', 'claude-3.5', or 'gemini-2.0'
    n_days : int
        Number of recent days to include in prompt (default: 30)
    
    Returns:
    --------
    np.array
        Predictions for the forecast horizon
    """
    # Format data for LLM
    data_str = format_data_for_llm(data, n_days=n_days)
    prompt = create_forecast_prompt(data_str, horizon=horizon)
    
    # Call appropriate LLM
    if model_name == 'gpt-4o':
        predictions = call_openai_gpt4o(prompt)
    elif model_name == 'claude-3.5':
        predictions = call_anthropic_claude(prompt)
    elif model_name == 'gemini-2.0':
        predictions = call_google_gemini(prompt)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    if predictions is None:
        # Fallback: use simple average
        avg_temp = data[target_col].tail(7).mean()
        predictions = [avg_temp] * horizon
    
    # Ensure we have the right number of predictions
    if len(predictions) != horizon:
        if len(predictions) > horizon:
            predictions = predictions[:horizon]
        else:
            # Extend with last value
            last_val = predictions[-1] if predictions else data[target_col].iloc[-1]
            predictions.extend([last_val] * (horizon - len(predictions)))
    
    return np.array(predictions)

