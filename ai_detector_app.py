import tkinter as tk
from tkinter import scrolledtext, messagebox
import joblib
import re

# Polskie stopwords
POLISH_STOPWORDS = {
    'i', 'w', 'z', 'na', 'do', 'dla', 'się', 'że', 'to', 'od', 'po', 'o', 'przy', 
    'ze', 'jako', 'przez', 'oraz', 'pod', 'tej', 'tym', 'jego', 'jej', 'czy', 'ale', 
    'lub', 'który', 'która', 'które', 'został', 'została', 'zostały', 'jest', 'są', 
    'był', 'była', 'były', 'będzie', 'będą', 'być', 'ma', 'mają', 'może', 'można',
    'za', 'przed', 'więc', 'także', 'już', 'jak', 'tu', 'tam', 'nie', 'bez', 'tak',
    'bardzo', 'tylko', 'jeszcze', 'zawsze', 'nigdy', 'co', 'kto', 'kiedy', 'gdzie',
    'a', 'by', 'bo', 'ni', 'niż', 'gdy', 'gdyż', 'jeśli', 'aby', 'żeby', 'lecz',
    'nad', 'jej', 'mu', 'go', 'im', 'mi', 'nas', 'was', 'ich', 'ją', 'on', 'ona',
    'ono', 'oni', 'one', 'my', 'wy', 'ja', 'ty', 'ten', 'ta', 'te', 'tego', 'tej',
    'tych', 'tym', 'temu', 'tę', 'tym', 'się', 'sobie', 'sam', 'sama', 'każdy',
    'wszystko', 'wszystkie', 'wszyscy', 'inne', 'inny', 'inna', 'jeden', 'jedna',
    'jedno', 'dwa', 'trzy', 'cztery', 'pięć'
}

def preprocess_polish(text):
    try:
        text = text.lower()
        text = re.sub(r"[^a-ząćęłńóśźż\s]", " ", text)
        tokens = text.split()
        tokens = [t for t in tokens if t not in POLISH_STOPWORDS and len(t) > 2]
        return " ".join(tokens)
    except Exception as e:
        print(f"Błąd w preprocessingu: {e}")
        return ""

class AIDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Detektor Tekstów AI vs Human")
        self.root.geometry("700x500")
        
        try:
            self.model = joblib.load('model_pl.pkl')
            self.vectorizer = joblib.load('vectorizer_pl.pkl')
        except FileNotFoundError:
            messagebox.showerror("Błąd", "Nie znaleziono plików modelu!\nUpewnij się, że model_pl.pkl i vectorizer_pl.pkl są w tym samym katalogu.")
            self.root.destroy()
            return
        
        title_label = tk.Label(root, text="Detektor Tekstów AI vs Human", 
                              font=("Arial", 16, "bold"))
        title_label.pack(pady=10)
        
        info_label = tk.Label(root, text="Wklej tekst poniżej i kliknij 'Oceń'", 
                             font=("Arial", 10))
        info_label.pack()
        
        text_frame = tk.Frame(root)
        text_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        self.text_area = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, 
                                                    font=("Arial", 11),
                                                    height=15)
        self.text_area.pack(fill=tk.BOTH, expand=True)
        
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)
        
        self.evaluate_btn = tk.Button(btn_frame, text="Oceń", 
                                      command=self.evaluate_text,
                                      font=("Arial", 12, "bold"),
                                      bg="#4CAF50", fg="white",
                                      padx=30, pady=10,
                                      cursor="hand2")
        self.evaluate_btn.pack(side=tk.LEFT, padx=5)
        
        self.clear_btn = tk.Button(btn_frame, text="Wyczyść", 
                                  command=self.clear_text,
                                  font=("Arial", 12),
                                  bg="#f44336", fg="white",
                                  padx=20, pady=10,
                                  cursor="hand2")
        self.clear_btn.pack(side=tk.LEFT, padx=5)
        
        result_frame = tk.Frame(root, bg="#f0f0f0", relief=tk.SUNKEN, bd=2)
        result_frame.pack(pady=10, padx=20, fill=tk.X)
        
        self.result_label = tk.Label(result_frame, text="Wynik pojawi się tutaj...", 
                                     font=("Arial", 14, "bold"),
                                     bg="#f0f0f0", pady=15)
        self.result_label.pack()
    
    def evaluate_text(self):
        text = self.text_area.get("1.0", tk.END).strip()
        
        if not text:
            messagebox.showwarning("Uwaga", "Proszę wpisać tekst do oceny!")
            return
        
        try:
            text_processed = preprocess_polish(text)
            
            if not text_processed:
                messagebox.showwarning("Uwaga", "Tekst jest zbyt krótki lub nie zawiera znaczących słów!")
                return
            
            X = self.vectorizer.transform([text_processed])
            
            prediction = self.model.predict(X)[0]
            
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(X)[0]
                confidence = max(proba) * 100
            elif hasattr(self.model, 'decision_function'):
                decision = self.model.decision_function(X)[0]
                confidence = abs(decision) / (abs(decision) + 1) * 100
            else:
                confidence = None
            
            if prediction == "AI":
                color = "#FF9800"
                result_text = f"TEKST WYGENEROWANY PRZEZ AI"
            else:
                color = "#2196F3"
                result_text = f"TEKST NAPISANY PRZEZ CZŁOWIEKA"
            
            if confidence is not None:
                result_text += f"\nPewność: {confidence:.1f}%"
            
            self.result_label.config(text=result_text, fg=color)
            
        except Exception as e:
            messagebox.showerror("Błąd", f"Wystąpił błąd podczas oceny:\n{str(e)}")
    
    def clear_text(self):
        self.text_area.delete("1.0", tk.END)
        self.result_label.config(text="Wynik pojawi się tutaj...", fg="black")

def main():
    root = tk.Tk()
    app = AIDetectorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
