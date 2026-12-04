# Run from a Colab cell with:  exec(open('/content/tl/backend/research/colab_humanizer_cell.py').read())
import os
try:
    from google.colab import userdata
    os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
    print("Groq key found (not printed)")
except Exception as e:  # noqa: BLE001
    print("No Groq key available:", type(e).__name__)
get_ipython().system("cd /content/tl && git pull -q && bash backend/research/colab_humanizer.sh")  # noqa: F821
