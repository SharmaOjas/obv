# This is final file

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime
import plotly.graph_objects as go
import plotly.subplots as sp
from io import StringIO
import warnings
import urllib3
import time
from scipy.signal import find_peaks
import json
import concurrent.futures

# Try to import Groq
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

warnings.filterwarnings('ignore')
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Streamlit Configuration
st.set_page_config(layout="wide")

# Initialize session state
if 'results' not in st.session_state:
    st.session_state.results = []
if 'filtered_df' not in st.session_state:
    st.session_state.filtered_df = pd.DataFrame()
if 'all_symbols' not in st.session_state:
    st.session_state.all_symbols = []
if 'nse_stocks' not in st.session_state:
    st.session_state.nse_stocks = []
if 'bse_stocks' not in st.session_state:
    st.session_state.bse_stocks = []
if 'nse500_stocks' not in st.session_state:
    st.session_state.nse500_stocks = []
if 'ai_summary' not in st.session_state:
    st.session_state.ai_summary = ""

# AI Summary Function using Groq
def generate_ai_summary(df, api_key):
    """Generate AI-powered summary of OBV analysis results using Groq"""
    if not GROQ_AVAILABLE:
        return "❌ Groq not installed. Run: pip install groq"
    
    if df.empty:
        return "No data to analyze."
    
    try:
        client = Groq(api_key=api_key)
        
        # Prepare summary statistics
        total_stocks = len(df)
        bullish_count = len(df[df['Divergence'] == 'Bullish Divergence'])
        bearish_count = len(df[df['Divergence'] == 'Bearish Divergence'])
        
        # Get top bullish and bearish candidates (Sorted by Volume for liquidity/relevance)
        bullish_df = df[df['Divergence'] == 'Bullish Divergence'].sort_values('Volume', ascending=False).head(5)
        bearish_df = df[df['Divergence'] == 'Bearish Divergence'].sort_values('Volume', ascending=False).head(5)
        
        # Calculate averages
        avg_volume = df['Volume'].mean() if 'Volume' in df else 0
        
        # Create data summary for AI
        data_summary = f"""
        OBV Divergence Analysis Summary:
        - Total stocks analyzed: {total_stocks}
        - Bullish Divergences found: {bullish_count}
        - Bearish Divergences found: {bearish_count}
        - Average trading volume: {avg_volume:,.0f}
        
        Top Bullish Candidates (buy signals):
        {bullish_df[['Symbol', 'OBV Trend', 'Volume']].to_string() if not bullish_df.empty else 'None found'}
        
        Top Bearish Candidates (sell/avoid signals):
        {bearish_df[['Symbol', 'OBV Trend', 'Volume']].to_string() if not bearish_df.empty else 'None found'}
        
        Full Data Sample (first 20 rows):
        {df.head(20).to_string()}
        """
        
        prompt = f"""You are an expert Indian stock market analyst specializing in technical analysis and OBV (On-Balance Volume) divergence patterns.

Analyze the following OBV divergence screening results and provide:

1. **📊 Market Overview** (2-3 sentences): Overall market sentiment based on bullish vs bearish divergence ratio

2. **🟢 Top Bullish Picks** (3-5 stocks): Identify the strongest bullish divergence candidates with brief reasoning

3. **🔴 Cautionary Stocks** (3-5 stocks): Identify stocks showing bearish divergence that investors should be cautious about

4. **💡 Key Insights**: Any notable patterns, sector trends, or unusual observations

5. **⚡ Action Items**: 2-3 specific, actionable recommendations for traders

Keep your analysis concise, professional, and focused on actionable insights. Use Indian market context.

Data:
{data_summary}
"""
        
        # Use Groq API with llama model
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "user", "content": prompt}
            ],
            model="llama-3.3-70b-versatile",  # Fast and capable model
            temperature=0.7,
            max_tokens=2000
        )
        
        return chat_completion.choices[0].message.content
        
    except Exception as e:
        return f"❌ Error generating AI summary: {str(e)}"

# Custom CSS Styling
st.markdown("""
<style>
    .header-center { text-align: center; }
    div.stButton > button { color: white!important; background-color: #C70039; transition: all .3s ease; }
    div.stButton > button:hover { transform: scale(1.05); box-shadow:0px 4px 10px rgba(0,0,0,0.2); background-color:#A0002D!important; }
</style>
""", unsafe_allow_html=True)

st.title("📈 NSE/BSE OBV Divergence Analyzer")

# Functions to fetch all stocks dynamically
@st.cache_data(ttl=86400)  # Cache for 24 hours
def fetch_all_nse_stocks():
    """Fetch all NSE stocks dynamically from NSE India"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
        
        # Method 1: Try NSE equity list
        url = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
        response = requests.get(url, headers=headers, timeout=30, verify=False)
        
        if response.status_code == 200:
            df = pd.read_csv(StringIO(response.text))
            symbols = df['SYMBOL'].tolist()
            st.success(f"✅ Fetched {len(symbols)} NSE stocks")
            return symbols
        
        # Fallback: Try alternative source
        st.warning("Primary NSE source failed, using fallback...")
        return get_nse_fallback_list()
        
    except Exception as e:
        st.error(f"Error fetching NSE stocks: {str(e)}")
        return get_nse_fallback_list()

@st.cache_data(ttl=86400)
def fetch_nse500_stocks():
    """Fetch NSE 500 (Nifty 500) stocks dynamically"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Connection': 'keep-alive',
        }
        
        # Try to fetch from NSE indices
        url = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
        
        for attempt in range(3):  # 3 retries
            try:
                response = requests.get(url, headers=headers, timeout=30, verify=False)
                if response.status_code == 200:
                    df = pd.read_csv(StringIO(response.text))
                    # The CSV has a 'Symbol' column
                    symbols = df['Symbol'].tolist()
                    st.success(f"✅ Fetched {len(symbols)} NSE 500 stocks")
                    return symbols
            except:
                time.sleep(2)  # Wait before retry
                continue
        
        # Fallback to comprehensive list
        st.warning("Using NSE 500 fallback list...")
        return get_nse500_fallback_list()
        
    except Exception as e:
        st.error(f"Error fetching NSE 500: {str(e)}")
        return get_nse500_fallback_list()

@st.cache_data(ttl=86400)
def fetch_all_bse_stocks():
    """Fetch all BSE stocks dynamically with retries"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'application/json',
        }
        
        # BSE API with retry logic
        url = "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?Group=&Scripcode=&industry=&segment=Equity&status=Active"
        
        for attempt in range(3):  # 3 retries
            try:
                response = requests.get(url, headers=headers, timeout=30, verify=False)
                if response.status_code == 200:
                    data = response.json()
                    symbols = [item['scrip_cd'] for item in data.get('Table', [])]
                    st.success(f"✅ Fetched {len(symbols)} BSE stocks")
                    return symbols
            except:
                time.sleep(3)  # Wait before retry
                continue
        
        st.warning("Primary BSE source failed, using fallback...")
        return get_bse_fallback_list()
        
    except Exception as e:
        st.error(f"Error fetching BSE stocks: {str(e)}")
        return get_bse_fallback_list()

def get_nse_fallback_list():
    """Fallback list of major NSE stocks (Top 100)"""
    return [
        "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC", "SBIN", 
        "BHARTIARTL", "KOTAKBANK", "BAJFINANCE", "LT", "ASIANPAINT", "AXISBANK", "MARUTI",
        "SUNPHARMA", "TITAN", "ULTRACEMCO", "NESTLEIND", "WIPRO", "DMART", "HCLTECH",
        "TECHM", "POWERGRID", "BAJAJFINSV", "NTPC", "TATAMOTORS", "COALINDIA", "ADANIPORTS",
        "ONGC", "HINDALCO", "GRASIM", "JSWSTEEL", "CIPLA", "DRREDDY", "EICHERMOT",
        "BRITANNIA", "APOLLOHOSP", "DIVISLAB", "GODREJCP", "PIDILITIND", "BERGEPAINT",
        "INDUSINDBK", "BANKBARODA", "SIEMENS", "DLF", "BAJAJ-AUTO", "TATASTEEL", "ADANIENT", 
        "VEDL", "TATACONSUM", "DABUR", "MARICO", "SBILIFE", "HDFCLIFE", "ICICIPRULI",
        "MUTHOOTFIN", "AMBUJACEM", "ACC", "SHREECEM", "RAMCOCEM", "GLAND", "BIOCON",
        "TORNTPHARM", "ZYDUSLIFE", "LAURUSLABS", "APOLLOTYRE", "MRF", "BALKRISIND",
        "CEAT", "TVSMOTOR", "HEROMOTOCO", "BAJAJ-AUTO", "M&M", "ESCORTS", "ASHOKLEY",
        "TATACHEM", "PIDILITIND", "DEEPAKNTR", "UPL", "AAVAS", "LICHSGFIN", "SBICARD",
        "BANDHANBNK", "FEDERALBNK", "IDFCFIRSTB", "PFC", "RECLTD", "IRCTC", "CONCOR",
        "GAIL", "IOC", "BPCL", "HINDPETRO", "ATGL", "IGL", "MGL", "PETRONET"
    ]

def get_nse500_fallback_list():
    """Comprehensive NSE 500 fallback list"""
    # This is a curated list of NSE 500 stocks as of 2025
    nse500 = [
        # Nifty 50 (Top 50)
        "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC", "SBIN",
        "BHARTIARTL", "KOTAKBANK", "BAJFINANCE", "LT", "ASIANPAINT", "AXISBANK", "MARUTI",
        "SUNPHARMA", "TITAN", "ULTRACEMCO", "NESTLEIND", "WIPRO", "DMART", "HCLTECH",
        "TECHM", "POWERGRID", "BAJAJFINSV", "NTPC", "TATAMOTORS", "COALINDIA", "ADANIPORTS",
        "ONGC", "HINDALCO", "GRASIM", "JSWSTEEL", "CIPLA", "DRREDDY", "EICHERMOT",
        "BRITANNIA", "APOLLOHOSP", "DIVISLAB", "GODREJCP", "PIDILITIND", "INDUSINDBK",
        "BANKBARODA", "SIEMENS", "DLF", "BAJAJ-AUTO", "TATASTEEL", "ADANIENT", "VEDL", "BERGEPAINT",
        
        # Next 100 (51-150)
        "TATACONSUM", "DABUR", "MARICO", "SBILIFE", "HDFCLIFE", "ICICIPRULI", "MUTHOOTFIN",
        "AMBUJACEM", "ACC", "SHREECEM", "RAMCOCEM", "GLAND", "BIOCON", "TORNTPHARM",
        "ZYDUSLIFE", "LAURUSLABS", "APOLLOTYRE", "MRF", "BALKRISIND", "CEAT", "TVSMOTOR",
        "HEROMOTOCO", "M&M", "ESCORTS", "ASHOKLEY", "TATACHEM", "DEEPAKNTR", "UPL",
        "AAVAS", "LICHSGFIN", "SBICARD", "BANDHANBNK", "FEDERALBNK", "IDFCFIRSTB",
        "PFC", "RECLTD", "IRCTC", "CONCOR", "GAIL", "IOC", "BPCL", "HINDPETRO",
        "ATGL", "IGL", "MGL", "PETRONET", "ADANIGREEN", "TATAPOWER", "TORNTPOWER",
        "NHPC", "SJVN", "INDHOTEL", "OBEROIRLTY", "GODREJPROP", "PRESTIGE", "DLF",
        "BRIGADE", "PHOENIXLTD", "JUBLFOOD", "DEVYANI", "WESTLIFE", "SAPPHIRE", "TRENT",
        "ABFRL", "RAYMOND", "ARVIND", "VARDHMAN", "WELSPUNIND", "TRIDENT", "KPR",
        "PAGEIND", "IEX", "ADANIPOWER", "CESC", "JSPL", "JINDALSTEL", "SAIL", "NMDC",
        "VEDL", "HINDZINC", "NATIONALUM", "TATASTEEL", "JSWSTEEL", "HINDALCO", "RATNAMANI",
        "APL", "ASTRAL", "SUPREME", "POLYCAB", "HAVELLS", "CROMPTON", "BAJAJHLDNG",
        "TATAELXSI", "PERSISTENT", "COFORGE", "MPHASIS", "LTI", "LTTS", "CYIENT",
        
        # Next 150 (151-300)
        "OFSS", "KPITTECH", "SONATSOFTW", "MINDTREE", "ZENSARTECH", "RBLBANK", "YESBANK",
        "PNB", "UNIONBANK", "CANBK", "CENTRALBK", "IOB", "INDIANB", "ORIENTBK",
        "JKBANK", "DCBBANK", "SOUTHBANK", "UJJIVAN", "EQUITAS", "AUBANK", "SURYODAY",
        "CHOLAFIN", "M&MFIN", "SRTRANSFIN", "MANAPPURAM", "MASFIN", "EDELWEISS",
        "MOTILALOFS", "IIFL", "ANGELONE", "CDSL", "CAMS", "KFINTECH", "NUVAMA",
        "JSWENERGY", "ADANITRANS", "ADANIGAS", "ADANIENSOL", "IIFLWAM", "ABCAPITAL",
        "DELTACORP", "PVR", "INOXLEISUR", "WONDERLA", "SAREGAMA", "TIPS", "BALAJI",
        "NETWORK18", "TV18BRDCST", "ZEEL", "SUNTV", "NAZARA", "ROUTE", "ZOMATO",
        "NYKAA", "PAYTM", "POLICYBZR", "DELHIVERY", "BLUEDART", "VRL", "MAHLOG",
        "TCI", "AEGISCHEM", "NAVINFLUOR", "SRF", "ATUL", "ALKYLAMINE", "CLEAN",
        "SUMICHEM", "GHCL", "DCMSHRIRAM", "CHAMBLFERT", "GNFC", "COROMANDEL", "KHAICHEM",
        "FACT", "RCF", "NFL", "GSFC", "PIIND", "EIDPARRY", "BALRAMCHIN", "DHAMPUR",
        "DWARIKESH", "TRIVENI", "SHREERENUKA", "BAJAJHIND", "EMAMILTD", "JYOTHYLAB",
        "RADICO", "GLOBUSSPR", "VMART", "SHOPERSTOP", "TATATECH", "TATAINVEST",
        
        # Next 200 (301-500)
        "BEL", "HAL", "MAZAGON", "GRSE", "BEML", "BHEL", "RAILTEL", "RVNL",
        "IRFC", "IRCON", "RITES", "COCHINSHIP", "HUDCO", "NBCC", "NCC", "KEC",
        "KALPATPOWR", "THERMAX", "ABB", "VOLTAMP", "SCHNEIDER", "CUMMINSIND", "BOSCHLTD",
        "SCHAEFFLER", "SKFINDIA", "TIMKEN", "CENTRALBK", "FINEORG", "TATACOMM", "ROUTE",
        "AARTIIND", "NOCIL", "AARTI", "TATVA", "NEULANDLAB", "LALPATHLAB", "METROPOLIS",
        "THYROCARE", "KRSNAA", "KIMS", "VIJAYA", "YASH", "RAINBOW", "MAXHEALTH",
        "FORTIS", "NARAYANHRUD", "STARHEALTH", "CARERATING", "ICRA", "CRISIL",
        "SOBHA", "MAHLIFE", "IBREALEST", "LODHA", "MACROTECH", "SUNTECK", "KOLTE",
        "MAHINDCIE", "MOTHERSON", "ENDURANCE", "SONA", "SUPRAJIT", "BHARAT", "GABRIEL",
        "WABCOINDIA", "RVNL", "TEJASNET", "HAPPSTMNDS", "INTELLECT", "RAMCOIND",
        "FINCABLES", "RCF", "GNFC", "NAVNETEDUL", "APTECH", "NIIT", "NIITLTD",
        "ZENSAR", "HEXAWARE", "BIRLASOFT", "L&TFH", "IIFLWAM", "PEL", "VOLTAS",
        "BLUESTAR", "AMBER", "SYMPHONY", "ORIENTELEC", "DIXON", "ROUTE", "ELGIEQUIP",
        "GRINDWELL", "CARBORUNIV", "FINEORG", "HIMATSEIDE", "CENTURYPLY", "GREENPLY",
        "RELAXO", "BATA", "REDINGTON", "RSWM", "SPANDANA", "APTUS", "HOME",
        "STFC", "CREDITACC", "UGROCAP", "FUSION", "FINPIPE", "AUROPHARMA", "ALKEM",
        "AJANTPHARM", "APLAPOLLO", "ASTERDM", "TRIVENI", "EIHOTEL", "LEMONTREE",
        "CHALET", "MAHINDCIE", "SWANENERGY", "CESC", "PAISALO", "AEGISLOG", "BLUEDART"
    ]
    return nse500[:500]  # Ensure exactly 500

def get_bse_fallback_list():
    """Fallback list of major BSE stocks (BSE 500)"""
    return [
        "500325", "532540", "500180", "532174", "500209", "500696", "500112", "500087",
        "532454", "500247", "500034", "500010", "532215", "532977", "532898", "524715",
        # Add more BSE scrip codes as needed...
    ]

@st.cache_data(ttl=3600)
def get_nifty50_stocks():
    """Fetch NIFTY 50 constituents"""
    nifty50 = [
        "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC", "SBIN",
        "BHARTIARTL", "KOTAKBANK", "BAJFINANCE", "LT", "ASIANPAINT", "AXISBANK", "MARUTI",
        "SUNPHARMA", "TITAN", "ULTRACEMCO", "NESTLEIND", "WIPRO", "DMART", "HCLTECH",
        "TECHM", "POWERGRID", "BAJAJFINSV", "NTPC", "TATAMOTORS", "COALINDIA", "ADANIPORTS",
        "ONGC", "HINDALCO", "GRASIM", "JSWSTEEL", "CIPLA", "DRREDDY", "EICHERMOT",
        "BRITANNIA", "APOLLOHOSP", "DIVISLAB", "GODREJCP", "PIDILITIND", "BERGEPAINT",
        "INDUSINDBK", "BANKBARODA", "SIEMENS", "DLF", "BAJAJ-AUTO", "TATASTEEL", "ADANIENT", "VEDL"
    ]
    return nifty50

# Sidebar Configuration
st.sidebar.header("Configuration")
dataset_choice = st.sidebar.selectbox(
    "Select Dataset", 
    ["NSE 500 (Recommended)", "All NSE Stocks", "All BSE Stocks", "NIFTY 50", "Custom List"], 
    index=0  # NSE 500 as default
)

period_options = {"1 Month": "1mo", "3 Months": "3mo", "6 Months": "6mo", "1 Year": "1y", "2 Years": "2y"}
selected_period = st.sidebar.selectbox("Time Period", list(period_options.keys()), index=3)

st.sidebar.subheader("OBV Parameters")
obv_lookback = st.sidebar.slider("OBV Lookback", 10, 50, 20)
divergence_threshold = st.sidebar.slider("Divergence Threshold (%)", 5, 25, 10)
min_volume = st.sidebar.number_input("Min Volume", 100000)

# Add cache clear button
if st.sidebar.button("🗑️ Clear Cache & Refresh"):
    st.cache_data.clear()
    st.rerun()

# AI Settings
st.sidebar.subheader("🤖 AI Analysis")
groq_api_key = st.sidebar.text_input(
    "Groq API Key", 
    type="password", 
    help="Get your free API key from https://console.groq.com/keys"
)
if not GROQ_AVAILABLE:
    st.sidebar.warning("Install: pip install groq")

# Dynamic stock count based on selection
if dataset_choice == "NSE 500 (Recommended)":
    if st.sidebar.button("🔄 Load NSE 500 Stocks"):
        with st.spinner("Fetching NSE 500 stocks..."):
            st.session_state.nse500_stocks = fetch_nse500_stocks()
    
    if st.session_state.nse500_stocks:
        st.sidebar.success(f"Loaded {len(st.session_state.nse500_stocks)} NSE 500 stocks")
        max_stocks = len(st.session_state.nse500_stocks)
        num_stocks = st.sidebar.slider("Stocks to Analyze", 5, max_stocks, min(100, max_stocks))
    else:
        num_stocks = 100

elif dataset_choice == "All NSE Stocks":
    if st.sidebar.button("🔄 Load All NSE Stocks"):
        with st.spinner("Fetching all NSE stocks..."):
            st.session_state.nse_stocks = fetch_all_nse_stocks()
    
    if st.session_state.nse_stocks:
        st.sidebar.success(f"Loaded {len(st.session_state.nse_stocks)} NSE stocks")
        max_stocks = len(st.session_state.nse_stocks)
        num_stocks = st.sidebar.slider("Stocks to Analyze", 5, max_stocks, 50)
    else:
        num_stocks = 50


elif dataset_choice == "All BSE Stocks":
    if st.sidebar.button("🔄 Load All BSE Stocks"):
        with st.spinner("Fetching all BSE stocks..."):
            st.session_state.bse_stocks = fetch_all_bse_stocks()
    
    if st.session_state.bse_stocks:
        st.sidebar.success(f"Loaded {len(st.session_state.bse_stocks)} BSE stocks")
        max_stocks = len(st.session_state.bse_stocks)
        num_stocks = st.sidebar.slider("Stocks to Analyze", 5, min(max_stocks, 500), 50)
    else:
        num_stocks = 50
        
else:
    custom_input = st.sidebar.text_area("Paste symbols (one per line, e.g. RELIANCE.NS)")
    custom_symbols = [s.strip() for s in custom_input.split('\n') if s.strip()]
    num_stocks = st.sidebar.slider("Stocks to Analyze", 5, len(custom_symbols) if custom_symbols else 50, min(15, len(custom_symbols) if custom_symbols else 15))

# Stock search input
st.sidebar.subheader("Single Stock Query")
user_stock = st.sidebar.text_input("Enter symbol (e.g. RELIANCE.NS)")

def get_symbols():
    """Get symbols based on selected dataset"""
    if dataset_choice == "NSE 500 (Recommended)":
        if st.session_state.nse500_stocks:
            symbols = st.session_state.nse500_stocks[:num_stocks]
            return [f"{s}.NS" for s in symbols]
        else:
            st.warning("Please click 'Load NSE 500 Stocks' first")
            return []
    
    elif dataset_choice == "All NSE Stocks":
        if st.session_state.nse_stocks:
            symbols = st.session_state.nse_stocks[:num_stocks]
            return [f"{s}.NS" for s in symbols]
        else:
            st.warning("Please click 'Load All NSE Stocks' first")
            return []
            
    elif dataset_choice == "All BSE Stocks":
        if st.session_state.bse_stocks:
            symbols = st.session_state.bse_stocks[:num_stocks]
            return [f"{s}.BO" for s in symbols]
        else:
            st.warning("Please click 'Load All BSE Stocks' first")
            return []
            
    elif dataset_choice == "NIFTY 50":
        symbols = get_nifty50_stocks()
        return [f"{s}.NS" for s in symbols[:num_stocks]]
        
    else:  # Custom List
        if custom_symbols:
            return custom_symbols[:num_stocks]
        else:
            st.warning("Please enter symbols in the custom list")
            return []

def calculate_obv(df):
    """Calculate On-Balance Volume"""
    price_change = np.sign(df['Close'].diff())
    return (price_change * df['Volume']).fillna(0).cumsum()

def detect_div(price, obv):
    """Improved Structural Divergence detection.
    
    Change:
    - Looks at last 3 peaks/troughs
    - Picks the 'current' point (Start Date) based on HIGHEST PROMINENCE (Structural Pivot)
    - Returns exact indices tuple: (status, idx1, idx2)
    """
    n = len(price)
    if n < 40:
        return "No Divergence", None, None
    
    # Dynamic distance settings
    min_distance = max(2, n // 20)
    prominence_threshold = (price.max() - price.min()) * 0.02
    
    # Find all peaks/troughs
    price_peaks, peak_props = find_peaks(price, distance=min_distance, prominence=prominence_threshold)
    price_troughs, trough_props = find_peaks(-price, distance=min_distance, prominence=prominence_threshold)
    
    # --- BEARISH DIVERGENCE (Higher High Price, Lower High OBV) ---
    # Need at least 2 peaks. We look at the last 4 to find structural setup.
    if len(price_peaks) >= 2:
        # Consider the last peak as 'Point B' (End Date of divergence)
        idx_B = price_peaks[-1]
        
        # Look at up to 3 previous peaks as candidates for 'Point A'
        candidates = price_peaks[-4:-1] if len(price_peaks) >= 4 else price_peaks[:-1]
        
        # We need a candidate where:
        # 1. Price at B > Price at Candidate (Higher High)
        # 2. OBV at B < OBV at Candidate (Lower High)
        
        for idx_A in reversed(candidates): # Check from most recent backwards
            if (price.iloc[idx_B] > price.iloc[idx_A] and 
                obv.iloc[idx_B] < obv.iloc[idx_A]):
                
                # FOUND DIVERGENCE!
                # If we have multiple candidates, which one is "Structural"?
                # Ideally, we pick the one with highest prominence (deepest V-shape) if multiple match.
                # However, usually the first valid match going backwards is the relevant "swing".
                # For strict "Structural" logic, we could sort candidates by prominence, but 
                # time-proximity usually matters most for trading.
                # Let's stick to the FIRST valid match going backwards (most recent valid swing)
                # matching the "Structural Deviation" behavior.
                return "Bearish Divergence", idx_A, idx_B

    # --- BULLISH DIVERGENCE (Lower Low Price, Higher Low OBV) ---
    if len(price_troughs) >= 2:
        idx_B = price_troughs[-1]
        candidates = price_troughs[-4:-1] if len(price_troughs) >= 4 else price_troughs[:-1]
        
        for idx_A in reversed(candidates):
            if (price.iloc[idx_B] < price.iloc[idx_A] and 
                obv.iloc[idx_B] > obv.iloc[idx_A]):
                return "Bullish Divergence", idx_A, idx_B

    return "No Divergence", None, None

def percent_change_safe(start, end):
    """Calculate percentage change for PRICE values.
    Simple calculation since prices are always positive.
    """
    if pd.isna(start) or pd.isna(end) or start == 0:
        return np.nan
    return (end - start) / start * 100

def obv_percent_change_safe(start, end):
    """Calculate percentage change for OBV values.
    OBV can be negative or near-zero, so needs special handling.
    """
    if pd.isna(start) or pd.isna(end) or start == 0:
        return np.nan
    
    # OBV near zero produces unreliable percentages
    # Only apply threshold for OBV, not for price
    if abs(start) < 100:  # Reduced threshold from 1000
        return np.nan
    
    pct_change = (end - start) / abs(start) * 100
    
    # Only filter truly extreme values (>5000%)
    if abs(pct_change) > 5000:
        return np.nan
    
    return pct_change

def obv_trend_direction(obv_series, lookback):
    if len(obv_series) < lookback:
        return "Flat"
    delta = obv_series.iloc[-1] - obv_series.iloc[-lookback]
    return "Up" if delta > 0 else ("Down" if delta < 0 else "Flat")

def find_six_percent_runs(close_series, volume_series):
    events = []
    n = len(close_series)
    for i in range(n - 1):
        base = close_series.iloc[i]
        if base <= 0 or pd.isna(base):
            continue
        target = base * 1.06
        for j in range(i + 1, n):
            if close_series.iloc[j] >= target:
                pct = percent_change_safe(base, close_series.iloc[j])
                vol = volume_series.iloc[i+1:j+1].sum()
                events.append({
                    "Start Date": close_series.index[i],
                    "End Date": close_series.index[j],
                    "Pct Change": pct,
                    "Volume": vol
                })
                break
    events = sorted(events, key=lambda e: e["Pct Change"], reverse=True)[:3]
    return events

def summarize_metrics(df, t1=None, t2=None):
    # 1. FIX TIMEZONE: Convert to IST so dates match your broker
    if df.index.tz is None:
        try:
            df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
        except:
            pass # Keep as is if conversion fails
    else:
        try:
            df.index = df.index.tz_convert('Asia/Kolkata')
        except:
            pass

    current_date = df.index[-1]
    
    # Get current candle values
    current_high = float(df['High'].iloc[-1]) if 'High' in df else np.nan
    current_low = float(df['Low'].iloc[-1]) if 'Low' in df else np.nan
    current_obv = float(df['OBV'].iloc[-1])

    # 2. FIX HISTORICAL METRICS: Use Swing Points if available (Structural), else Range
    prev_high = np.nan
    prev_low = np.nan
    prev_high_date = current_date
    prev_low_date = current_date
    
    # Strategy:
    # If divergence detected (t1 is not None), report the metrics at t1 (Point A)
    # The user wants "Previous Swing High/Low". 
    # For Bearish Div: t1 is the Previous High Peak.
    # For Bullish Div: t1 is the Previous Low Trough.
    
    if t1 is not None and t1 in df.index:
        # Use the specific structural swing point
        prev_high = float(df.loc[t1]['High']) if 'High' in df else np.nan
        prev_low = float(df.loc[t1]['Low']) if 'Low' in df else np.nan
        prev_high_date = t1
        prev_low_date = t1
    else:
        # Fallback to simple range scan if no divergence (so table isn't empty)
        # Scan everything from start up to yesterday
        if len(df) >= 2:
            historical_df = df.iloc[:-1] 
            prev_date = df.index[-2]
            if not historical_df.empty:
                prev_high = float(historical_df['High'].max()) if 'High' in df else np.nan
                prev_low = float(historical_df['Low'].min()) if 'Low' in df else np.nan
                prev_high_date = historical_df['High'].idxmax() if 'High' in df else prev_date
                prev_low_date = historical_df['Low'].idxmin() if 'Low' in df else prev_date
        else:
            prev_high, prev_low = np.nan, np.nan
            prev_high_date, prev_low_date = current_date, current_date

    # Standard metrics
    obv_dir = obv_trend_direction(df['OBV'], lookback=obv_lookback)
    obv_change_pct = percent_change_safe(df['OBV'].iloc[-min(obv_lookback, len(df)-1)], df['OBV'].iloc[-1])
    obv_significant = not pd.isna(obv_change_pct) and abs(obv_change_pct) >= divergence_threshold
    
    anomalies = []
    if (df['Close'] <= 0).any(): 
        anomalies.append("Non-positive close detected")
    price_change_pct = percent_change_safe(df['Close'].iloc[-min(20, len(df)-1)], df['Close'].iloc[-1])
    if not pd.isna(price_change_pct) and (price_change_pct < -100 or price_change_pct > 1000):
        anomalies.append("Extreme price change computed; check base value")
    if not pd.isna(obv_change_pct) and (abs(obv_change_pct) > 100000):
        anomalies.append("Extreme OBV change computed; base near zero")
        
    notes = "; ".join(anomalies)
    six_events = find_six_percent_runs(df['Close'], df['Volume'])
    
    return {
        'Current High': current_high,
        'Current Low': current_low,
        'Previous High': prev_high,
        'Previous Low': prev_low,
        'Prev High Date': prev_high_date,
        'Prev Low Date': prev_low_date,
        'Current Date': current_date,
        'Current OBV': current_obv,
        'OBV Trend': obv_dir,
        'OBV Significant': '⚠️ Yes' if obv_significant else '— No',
        'Notes': notes,
        'SixPctEvents': six_events
    }

@st.cache_data(ttl=1800)
def analyze(symbols):
    """Analyze stocks for OBV divergence using Threading for speed"""
    res = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Helper function for a single stock
    def process_stock(sym):
        try:
            # Use period_options from the outer scope or pass it in. 
            # Note: streamlit cache functions run in a way that global access is usually fine for these constants,
            # but we need to ensure 'selected_period' and 'min_volume' are accessible or passed.
            # Since 'analyze' is called from the main script where these are defined in sidebar, 
            # we rely on the closure or arguments. However, st.cache_data might be tricky with globals if they change.
            # But the original code relied on them too.
            
            df = yf.Ticker(sym).history(period=period_options[selected_period])
            if df.empty or len(df) < 20:
                return None
                
            if df['Volume'].iloc[-1] < min_volume: 
                return None
            
            df['OBV'] = calculate_obv(df)
            div, idx1, idx2 = detect_div(df['Close'], df['OBV'])
            
            # Additional calculations matching original logic
            look = min(obv_lookback, len(df) - 1)
            pc = percent_change_safe(df['Close'].iloc[-2], df['Close'].iloc[-1]) if len(df) >= 2 else np.nan
            oc = obv_percent_change_safe(df['OBV'].iloc[-2], df['OBV'].iloc[-1]) if len(df) >= 2 else np.nan
            
            clean_symbol = sym.replace('.NS', '').replace('.BO', '')
            
            # Convert indices to timestamps for storage if they exist
            t1 = df.index[idx1] if idx1 is not None else None
            t2 = df.index[idx2] if idx2 is not None else None

            return {
                'Symbol': clean_symbol,
                'Price': df['Close'].iloc[-1],
                'Pchg': pc,
                'OBVchg': oc,
                'Div': div,
                'Vol': df['Volume'].iloc[-1],
                'Data': df,
                'lookback': obv_lookback,
                'DivPoint1': t1,
                'DivPoint2': t2
            }
            
        except Exception as e:
            return None

    # Parallel Execution
    completed = 0
    # Using a max_workers of 10 as recommended for a balance of speed and rate limits
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        # Submit all tasks
        future_to_stock = {executor.submit(process_stock, sym): sym for sym in symbols}
        
        for future in concurrent.futures.as_completed(future_to_stock):
            result = future.result()
            if result:
                res.append(result)
            
            completed += 1
            # Update progress
            progress_bar.progress(completed / len(symbols))
            status_text.text(f"Analyzing {completed}/{len(symbols)}...")
            
    progress_bar.empty()
    status_text.empty()
    return res

def process_results_to_dataframe(results):
    """Process analysis results into dataframes for display"""
    rows = []
    events_rows = []
    for r in results:
        # Pass stored swing points to summarize_metrics
        m = summarize_metrics(r['Data'], r.get('DivPoint1'), r.get('DivPoint2'))
        rows.append({
            'Symbol': r['Symbol'],
            'Current Date': m['Current Date'].strftime('%Y-%m-%d'),
            'Current High': round(m['Current High'], 2) if not pd.isna(m['Current High']) else np.nan,
            'Current Low': round(m['Current Low'], 2) if not pd.isna(m['Current Low']) else np.nan,
            'Previous High': round(m['Previous High'], 2) if not pd.isna(m['Previous High']) else np.nan,
            'Previous Low': round(m['Previous Low'], 2) if not pd.isna(m['Previous Low']) else np.nan,
            'Prev High Date': m['Prev High Date'].strftime('%Y-%m-%d'),
            'Prev Low Date': m['Prev Low Date'].strftime('%Y-%m-%d'),
            'Current OBV': round(m['Current OBV'], 2),
            'OBV Trend': m['OBV Trend'],
            # Values are already filtered in calculation functions
            'Daily OBV Change (%)': round(r['OBVchg'], 2) if not pd.isna(r['OBVchg']) else np.nan,
            'Significant OBV': m['OBV Significant'],
            'Daily Price Change (%)': round(r['Pchg'], 2) if not pd.isna(r['Pchg']) else np.nan,
            'Divergence': r['Div'],
            'Volume': int(r['Vol']),
            'Notes': m['Notes']
        })
        for e in m['SixPctEvents']:
            events_rows.append({
                'Symbol': r['Symbol'],
                'Start Date': e['Start Date'].strftime('%Y-%m-%d'),
                'End Date': e['End Date'].strftime('%Y-%m-%d'),
                'Pct Change': round(e['Pct Change'], 2),
                'Volume': int(e['Volume'])
            })
    return pd.DataFrame(rows), pd.DataFrame(events_rows)

def chart(stock):
    """Create interactive chart for stock"""
    df = stock['Data']
    fig = sp.make_subplots(
        rows=3, cols=1, 
        shared_xaxes=True, 
        subplot_titles=('Price', 'Volume', 'OBV'), 
        row_heights=[.33, .33, .34]
    )
    
    fig.add_trace(
        go.Scatter(x=df.index, y=df['Close'], line=dict(color='blue'), name='Price'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(
            x=df.index, 
            y=df['Volume'], 
            marker_color=['red' if c < o else 'green' for c, o in zip(df['Close'], df['Open'])],
            name='Volume'
        ),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=df.index, y=df['OBV'], line=dict(color='red'), name='OBV'),
        row=3, col=1
    )
    
    # Add OBV divergence trend line if divergence detected
    div_type = stock['Div']
    t1 = stock.get('DivPoint1')
    t2 = stock.get('DivPoint2')
    
    if div_type != "No Divergence" and t1 is not None and t2 is not None:
        # Use stored timestamps to get values
        try:
            p1 = df.loc[t1]['Close']
            p2 = df.loc[t2]['Close']
            o1 = df.loc[t1]['OBV']
            o2 = df.loc[t2]['OBV']
            
            # Volume trend for same period
            # Getting single volume values at the divergence points
            try:
                v1 = df.loc[t1]['Volume']
                v2 = df.loc[t2]['Volume']
            except KeyError:
                v1, v2 = 0, 0

            if div_type == "Bearish Divergence":
                # Price trend (higher high)
                fig.add_trace(
                    go.Scatter(x=[t1, t2], y=[p1, p2], 
                               mode='lines+markers', line=dict(color='purple', dash='dash', width=2), 
                               marker=dict(size=8), name='Price Higher High'),
                    row=1, col=1
                )
                # OBV trend at same price peak points (lower high = bearish)
                fig.add_trace(
                    go.Scatter(x=[t1, t2], y=[o1, o2], 
                               mode='lines+markers', line=dict(color='orange', dash='dash', width=2), 
                               marker=dict(size=8), name='OBV Lower High'),
                    row=3, col=1
                )
            
            elif div_type == "Bullish Divergence":
                # Price trend (lower low)
                fig.add_trace(
                    go.Scatter(x=[t1, t2], y=[p1, p2], 
                               mode='lines+markers', line=dict(color='purple', dash='dash', width=2), 
                               marker=dict(size=8), name='Price Lower Low'),
                    row=1, col=1
                )
                # OBV trend at same price trough points (higher low = bullish)
                fig.add_trace(
                    go.Scatter(x=[t1, t2], y=[o1, o2], 
                               mode='lines+markers', line=dict(color='green', dash='dash', width=2), 
                               marker=dict(size=8), name='OBV Higher Low'),
                    row=3, col=1
                )
            
            # Volume trend for same period (for both types)
            fig.add_trace(
                go.Scatter(x=[t1, t2], y=[v1, v2], 
                           mode='lines', line=dict(color='brown', dash='dash'), name='Volume Trend'),
                row=2, col=1
            )
            
        except KeyError:
            pass # Indices might not be found if dataframe changed
    
    fig.update_layout(height=800, showlegend=True)
    return fig

# Main logic
if st.sidebar.button("🚀 Run Batch Analysis"):
    syms = get_symbols()
    if syms:
        st.info(f"Analyzing {len(syms)} stocks from {dataset_choice}...")
        st.session_state.results = analyze(syms)
        st.session_state.filtered_df, st.session_state.events_df = process_results_to_dataframe(st.session_state.results)

if st.sidebar.button("🔍 Run Single Stock") and user_stock:
    if not (user_stock.endswith('.NS') or user_stock.endswith('.BO')):
        st.sidebar.error("Symbol must end with .NS or .BO")
    else:
        st.session_state.results = analyze([user_stock])
        # ... rest of the code
    rows = []
    for r in st.session_state.results:
        m = summarize_metrics(r['Data'])
        rows.append({
            'Symbol': r['Symbol'],
            'Current Date': m['Current Date'].strftime('%Y-%m-%d'),
            'Current High': round(m['Current High'], 2) if not pd.isna(m['Current High']) else np.nan,
            'Current Low': round(m['Current Low'], 2) if not pd.isna(m['Current Low']) else np.nan,
            'Previous High': round(m['Previous High'], 2) if not pd.isna(m['Previous High']) else np.nan,
            'Previous Low': round(m['Previous Low'], 2) if not pd.isna(m['Previous Low']) else np.nan,
            'Prev High Date': m['Prev High Date'].strftime('%Y-%m-%d'),
            'Prev Low Date': m['Prev Low Date'].strftime('%Y-%m-%d'),
            'Current OBV': round(m['Current OBV'], 2),
            'OBV Trend': m['OBV Trend'],
            'Daily OBV Change (%)': round(r['OBVchg'], 2),
            'Significant OBV': m['OBV Significant'],
            'Daily Price Change (%)': round(r['Pchg'], 2),
            'Divergence': r['Div'],
            'Volume': int(r['Vol']),
            'Notes': m['Notes']
        })
    st.session_state.filtered_df = pd.DataFrame(rows)
    events_rows = []
    for r in st.session_state.results:
        m = summarize_metrics(r['Data'])
        for e in m['SixPctEvents']:
            events_rows.append({
                'Symbol': r['Symbol'],
                'Start Date': e['Start Date'].strftime('%Y-%m-%d'),
                'End Date': e['End Date'].strftime('%Y-%m-%d'),
                'Pct Change': round(e['Pct Change'], 2),
                'Volume': int(e['Volume'])
            })
    st.session_state.events_df = pd.DataFrame(events_rows)

# Display results
if not st.session_state.filtered_df.empty:
    st.subheader("📊 Analysis Results")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        bullish = len(st.session_state.filtered_df[st.session_state.filtered_df['Divergence'] == 'Bullish Divergence'])
        st.metric("🟢 Bullish Divergences", bullish)
    with col2:
        bearish = len(st.session_state.filtered_df[st.session_state.filtered_df['Divergence'] == 'Bearish Divergence'])
        st.metric("🔴 Bearish Divergences", bearish)
    with col3:
        total = len(st.session_state.filtered_df)
        st.metric("📈 Total Analyzed", total)
    # with col4:
    #     avg_obv = st.session_state.filtered_df['OBV Change (%)'].mean()
    #     st.metric("📊 Avg OBV Change", f"{avg_obv:.1f}%")
    
    # Filtering options
    div_filter = st.selectbox(
        "Filter by Divergence", 
        ["All", "Bullish Divergence", "Bearish Divergence", "No Divergence"]
    )
    
    # Apply filters
    filtered_display = st.session_state.filtered_df.copy()
    if div_filter != "All":
        filtered_display = filtered_display[filtered_display['Divergence'] == div_filter]
    
    if not filtered_display.empty:
        st.dataframe(filtered_display, use_container_width=True)
        
        # Download button
        csv = filtered_display.to_csv(index=False)
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name=f"obv_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
        
        # AI Summary Section
        st.subheader("🤖 AI-Powered Analysis")
        col_ai1, col_ai2 = st.columns([3, 1])
        with col_ai2:
            if st.button("✨ Generate AI Summary", use_container_width=True):
                if not groq_api_key:
                    st.error("⚠️ Please enter your Groq API key in the sidebar")
                else:
                    with st.spinner("🧠 AI is analyzing your results..."):
                        st.session_state.ai_summary = generate_ai_summary(filtered_display, groq_api_key)
        
        # Display AI Summary if available
        if st.session_state.ai_summary:
            with st.expander("📋 AI Analysis Report", expanded=True):
                st.markdown(st.session_state.ai_summary)
        
        if 'events_df' in st.session_state and not st.session_state.events_df.empty:
            st.subheader("🚀 6%+ Increase Periods")
            st.dataframe(st.session_state.events_df, use_container_width=True)
        
        # Chart selection
        if len(filtered_display) > 0:
            st.subheader("📈 Individual Stock Chart")
            sel = st.selectbox("Select Symbol for Chart", filtered_display['Symbol'])
            if st.button("📊 Show Detailed Chart"):
                sd = next(r for r in st.session_state.results if r['Symbol'] == sel)
                st.plotly_chart(chart(sd), use_container_width=True)
                
                # Show metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Current Price", f"₹{sd['Price']:.2f}")
                with col2:
                    st.metric("Daily Price Change", f"{sd['Pchg']:.2f}%")
                with col3:
                    st.metric("Daily OBV Change", f"{sd['OBVchg']:.2f}%")
                
                if sd['Div'] == "Bullish Divergence":
                    st.success(f"🟢 {sd['Div']}")
                elif sd['Div'] == "Bearish Divergence":
                    st.error(f"🔴 {sd['Div']}")
                else:
                    st.info(f"⚪ {sd['Div']}")
else:
    st.info("👆 Select dataset, click 'Load' button, then 'Run Batch Analysis'")

# Footer
st.markdown("---")
st.markdown(
    "<div class='header-center'>📈 NSE/BSE OBV Divergence Analyzer | Data from Yahoo Finance</div>", 
    unsafe_allow_html=True
)
