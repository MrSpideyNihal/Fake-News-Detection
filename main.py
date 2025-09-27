import pandas as pd
import numpy as np
import re
import string
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
def download_nltk_data():
    """Download required NLTK data if not already present"""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("📥 Downloading NLTK punkt tokenizer...")
        nltk.download('punkt', quiet=True)

    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("📥 Downloading NLTK stopwords...")
        nltk.download('stopwords', quiet=True)

# Initialize NLTK downloads
download_nltk_data()

class FakeNewsDetector:
    def __init__(self):
        """Initialize the Fake News Detection System"""
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', lowercase=True)
        self.models = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'naive_bayes': MultinomialNB(),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        self.best_model = None
        self.best_model_name = None
        self.best_accuracy = 0
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.is_trained = False
        
    def preprocess_text(self, text):
        """
        Clean and preprocess text data with comprehensive cleaning
        """
        if pd.isna(text) or text is None or text.strip() == "":
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove user mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove punctuation and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove stopwords and apply stemming
        words = text.split()
        words = [self.stemmer.stem(word) for word in words 
                if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(words)
    
    def load_data(self, file_path=None):
        """
        Load data from CSV file or create enhanced sample data
        Expected CSV format: columns 'text' and 'label' (0=Real, 1=Fake)
        """
        if file_path and os.path.exists(file_path):
            try:
                print(f"📂 Loading data from {file_path}...")
                data = pd.read_csv(file_path)
                
                # Validate required columns
                if 'text' not in data.columns or 'label' not in data.columns:
                    print("❌ CSV must have 'text' and 'label' columns")
                    print("   Creating sample data instead...")
                    return self._create_sample_data()
                
                print(f"✅ Successfully loaded {len(data)} articles from file")
                print(f"   - Real news articles: {(data['label'] == 0).sum()}")
                print(f"   - Fake news articles: {(data['label'] == 1).sum()}")
                return data
                
            except Exception as e:
                print(f"❌ Error loading file: {str(e)}")
                print("   Creating sample data instead...")
        
        return self._create_sample_data()
    
    def _create_sample_data(self):
        """Create enhanced sample dataset for demonstration"""
        print("📝 Creating enhanced sample dataset for demonstration...")
        
        sample_data = {
            'text': [
                # Fake news examples (label = 1)
                "BREAKING: Scientists discover cure for all diseases in secret underground lab, big pharma trying to hide it",
                "SHOCKING: Aliens confirmed to be living among us, government finally admits decades-long cover-up",
                "URGENT: Vaccines contain dangerous mind-control chemicals, whistleblower doctor reveals truth",
                "EXCLUSIVE: Time traveler from 2050 warns about upcoming disasters that will destroy humanity",
                "Doctors HATE this one weird trick that cures cancer instantly without any treatment",
                "BREAKING: World leaders secretly controlled by reptilian overlords from another dimension",
                "Miracle diet pill helps you lose 50 pounds in 1 week without exercise or diet changes",
                "SHOCKING TRUTH: Moon landing was completely fake, new evidence proves NASA conspiracy",
                "Celebrity admits to selling soul to devil for fame and fortune in leaked interview",
                "URGENT WARNING: 5G towers causing coronavirus spread, government hiding evidence",
                "Local man discovers banks hate this simple trick to become millionaire overnight",
                "EXPOSED: Popular food brands secretly using human meat in their products",
                
                # Real news examples (label = 0)
                "Local weather forecast shows sunny skies ahead for weekend with temperatures reaching 75 degrees",
                "New peer-reviewed study shows regular exercise reduces risk of heart disease by 30 percent",
                "Research team at MIT publishes findings on climate change impacts in prestigious journal",
                "Economic indicators show steady growth in technology sector with unemployment declining",
                "Medical journal publishes latest breakthrough findings on diabetes treatment and prevention",
                "University researchers develop promising new renewable energy technology for solar panels",
                "Archaeological team discovers well-preserved ancient artifacts during excavation in Egypt",
                "Local community center opens new educational programs for senior citizens and families",
                "Stock market analysis reveals mixed results with healthcare and tech stocks leading gains",
                "Scientists at Stanford University conduct comprehensive study on sleep patterns and health",
                "Government announces new infrastructure investment plan to improve roads and bridges",
                "International trade agreements show positive impact on local manufacturing businesses",
                "Public health officials recommend annual flu vaccinations for vulnerable populations",
                "Educational institutions report increased enrollment in STEM programs across the country",
                "Environmental protection agency releases annual report on air quality improvements",
                "Local hospital introduces new patient care protocols to improve treatment outcomes"
            ],
            'label': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # First 12 are fake
                     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Last 16 are real
        }
        
        data = pd.DataFrame(sample_data)
        print(f"✅ Sample dataset created with {len(data)} articles")
        print(f"   - Real news articles: {(data['label'] == 0).sum()}")
        print(f"   - Fake news articles: {(data['label'] == 1).sum()}")
        
        return data
    
    def train_models(self, data):
        """
        Train multiple models and select the best performing one
        """
        print(f"\n🚀 Starting training with {len(data)} articles...")
        print("=" * 60)
        
        # Preprocess text data
        print("📝 Step 1/6: Preprocessing text data...")
        print("   - Converting to lowercase and removing URLs")
        print("   - Removing punctuation, numbers, and HTML tags")
        print("   - Removing stopwords and applying stemming")
        
        data['cleaned_text'] = data['text'].apply(self.preprocess_text)
        print(f"   ✅ Text preprocessing complete!")
        
        # Remove empty texts
        original_count = len(data)
        data = data[data['cleaned_text'].str.len() > 0]
        if original_count != len(data):
            print(f"   - Removed {original_count - len(data)} empty texts after preprocessing")
        
        # Split data
        print("\n🔀 Step 2/6: Splitting data into train/test sets...")
        X = data['cleaned_text']
        y = data['label']
        
        # Ensure we have both classes
        if len(y.unique()) < 2:
            raise ValueError("Dataset must contain both real (0) and fake (1) news examples")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"   - Training set: {len(X_train)} articles")
        print(f"   - Test set: {len(X_test)} articles")
        print(f"   - Training real/fake ratio: {(y_train==0).sum()}/{(y_train==1).sum()}")
        print(f"   ✅ Data split complete!")
        
        # Vectorize text
        print("\n🔢 Step 3/6: Converting text to numerical features...")
        print("   - Using TF-IDF vectorization with 5000 max features")
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        print(f"   - Training matrix shape: {X_train_vec.shape}")
        print(f"   - Test matrix shape: {X_test_vec.shape}")
        print(f"   ✅ Vectorization complete!")
        
        print(f"\n🤖 Step 4/6: Training {len(self.models)} machine learning models...")
        results = {}
        
        for i, (name, model) in enumerate(self.models.items(), 1):
            print(f"\n   Model {i}/{len(self.models)}: {name.replace('_', ' ').title()}")
            print(f"   {'=' * 35}")
            
            try:
                # Train model
                print("   🔄 Training in progress...")
                model.fit(X_train_vec, y_train)
                print("   ✅ Training complete!")
                
                # Make predictions
                print("   🎯 Making predictions on test set...")
                y_pred = model.predict(X_test_vec)
                
                # Calculate accuracy
                accuracy = accuracy_score(y_test, y_pred)
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'y_test': y_test,
                    'y_pred': y_pred
                }
                
                print(f"   📊 Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
                
                # Keep track of best model
                if accuracy > self.best_accuracy:
                    self.best_accuracy = accuracy
                    self.best_model = model
                    self.best_model_name = name
                    print("   🏆 New best model!")
                    
            except Exception as e:
                print(f"   ❌ Error training {name}: {str(e)}")
                continue
        
        if not results:
            raise Exception("❌ All model training failed!")
        
        print(f"\n🎉 Step 5/6: Model training complete!")
        print(f"   🏆 Best performing model: {self.best_model_name.replace('_', ' ').title()}")
        print(f"   📊 Best accuracy: {self.best_accuracy:.4f} ({self.best_accuracy*100:.2f}%)")
        
        print(f"\n✅ Step 6/6: All training steps completed successfully!")
        print("=" * 60)
        
        self.is_trained = True
        return results
    
    def predict(self, text):
        """
        Predict if a news article is fake or real with detailed analysis
        """
        if self.best_model is None:
            raise ValueError("❌ Model not trained yet. Please train the model first using train_models()")
        
        if not text or text.strip() == "":
            return {
                'prediction': 'Unknown',
                'confidence': 0.0,
                'fake_probability': 0.5,
                'real_probability': 0.5,
                'error': 'Empty text provided'
            }
        
        try:
            # Preprocess text
            cleaned_text = self.preprocess_text(text)
            
            if not cleaned_text:
                return {
                    'prediction': 'Unknown',
                    'confidence': 0.0,
                    'fake_probability': 0.5,
                    'real_probability': 0.5,
                    'warning': 'No meaningful text after preprocessing'
                }
            
            # Vectorize
            text_vec = self.vectorizer.transform([cleaned_text])
            
            # Predict
            prediction = self.best_model.predict(text_vec)[0]
            probabilities = self.best_model.predict_proba(text_vec)[0]
            
            return {
                'prediction': 'Fake' if prediction == 1 else 'Real',
                'confidence': max(probabilities),
                'fake_probability': probabilities[1] if len(probabilities) > 1 else 0.5,
                'real_probability': probabilities[0] if len(probabilities) > 0 else 0.5,
                'model_used': self.best_model_name
            }
            
        except Exception as e:
            return {
                'prediction': 'Error',
                'confidence': 0.0,
                'fake_probability': 0.5,
                'real_probability': 0.5,
                'error': str(e)
            }
    
    def evaluate_model(self, results):
        """
        Display comprehensive evaluation metrics
        """
        if self.best_model_name not in results:
            print("❌ No results available for evaluation")
            return
            
        best_result = results[self.best_model_name]
        y_test = best_result['y_test']
        y_pred = best_result['y_pred']
        
        print(f"\n📈 Detailed Evaluation for {self.best_model_name.replace('_', ' ').title()}:")
        print("=" * 60)
        print(f"🎯 Accuracy: {accuracy_score(y_test, y_pred):.4f} ({accuracy_score(y_test, y_pred)*100:.2f}%)")
        
        print("\n📊 Classification Report:")
        print("-" * 40)
        print(classification_report(y_test, y_pred, target_names=['Real News', 'Fake News']))
        
        # Confusion Matrix Visualization
        try:
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Real News', 'Fake News'], 
                       yticklabels=['Real News', 'Fake News'],
                       cbar_kws={'label': 'Number of Articles'})
            plt.title(f'Confusion Matrix - {self.best_model_name.replace("_", " ").title()}\n'
                     f'Accuracy: {accuracy_score(y_test, y_pred):.4f}', fontsize=14)
            plt.ylabel('Actual Label', fontsize=12)
            plt.xlabel('Predicted Label', fontsize=12)
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"⚠️  Could not display confusion matrix: {str(e)}")
        
        # Model comparison
        print(f"\n🏆 All Model Performance Comparison:")
        print("-" * 40)
        for name, result in results.items():
            acc = result['accuracy']
            status = "👑 BEST" if name == self.best_model_name else ""
            print(f"{name.replace('_', ' ').title():20}: {acc:.4f} ({acc*100:.2f}%) {status}")
    
    def save_model(self, filename='fake_news_model.pkl'):
        """
        Save the complete trained model with all components
        """
        if self.best_model is None:
            print("❌ No trained model to save. Please train a model first.")
            return False
            
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.best_model,
            'model_name': self.best_model_name,
            'best_accuracy': self.best_accuracy,
            'stemmer': self.stemmer,
            'stop_words': self.stop_words,
            'is_trained': self.is_trained,
            'version': '1.0'
        }
        
        try:
            joblib.dump(model_data, filename)
            print(f"\n💾 Model saved successfully!")
            print("-" * 30)
            print(f"📁 Filename: {filename}")
            print(f"🤖 Model: {self.best_model_name.replace('_', ' ').title()}")
            print(f"🎯 Accuracy: {self.best_accuracy:.4f} ({self.best_accuracy*100:.2f}%)")
            print(f"📏 File size: {os.path.getsize(filename) / 1024:.2f} KB")
            return True
        except Exception as e:
            print(f"❌ Error saving model: {str(e)}")
            return False
    
    def load_model(self, filename='fake_news_model.pkl'):
        """
        Load a pre-trained model with comprehensive error handling
        """
        if not os.path.exists(filename):
            print(f"❌ Model file '{filename}' not found.")
            print("   💡 Please train a model first or check the file path.")
            return False
        
        try:
            print(f"📂 Loading model from '{filename}'...")
            model_data = joblib.load(filename)
            
            # Load all components
            self.vectorizer = model_data['vectorizer']
            self.best_model = model_data['model']
            self.best_model_name = model_data['model_name']
            self.best_accuracy = model_data.get('best_accuracy', 0.0)
            self.is_trained = model_data.get('is_trained', True)
            
            # Load preprocessing components if available
            if 'stemmer' in model_data:
                self.stemmer = model_data['stemmer']
            if 'stop_words' in model_data:
                self.stop_words = model_data['stop_words']
            
            print(f"\n✅ Model loaded successfully!")
            print("-" * 30)
            print(f"🤖 Model: {self.best_model_name.replace('_', ' ').title()}")
            print(f"🎯 Accuracy: {self.best_accuracy:.4f} ({self.best_accuracy*100:.2f}%)")
            print(f"📏 File size: {os.path.getsize(filename) / 1024:.2f} KB")
            print(f"🚀 Status: Ready for predictions!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            print("   💡 The model file might be corrupted or incompatible.")
            return False
    
    def is_model_loaded(self):
        """Check if a model is currently loaded and ready"""
        return self.best_model is not None and self.is_trained
    
    def get_model_info(self):
        """Get information about the currently loaded model"""
        if not self.is_model_loaded():
            return "No model currently loaded."
        
        return {
            'model_name': self.best_model_name,
            'accuracy': self.best_accuracy,
            'is_trained': self.is_trained,
            'vectorizer_features': self.vectorizer.max_features if hasattr(self.vectorizer, 'max_features') else 'Unknown'
        }

# Utility Functions
def train_and_save_model(data_file=None, model_file='fake_news_model.pkl'):
    """
    Complete training pipeline - train new model and save it
    """
    print("🏋️  TRAINING NEW FAKE NEWS DETECTION MODEL")
    print("=" * 60)
    
    try:
        # Initialize detector
        detector = FakeNewsDetector()
        
        # Load data
        data = detector.load_data(data_file)
        
        # Train models
        results = detector.train_models(data)
        
        # Evaluate best model
        detector.evaluate_model(results)
        
        # Save the trained model
        success = detector.save_model(model_file)
        
        if success:
            print(f"\n🎉 SUCCESS! Model training and saving completed!")
            print(f"   You can now use load_and_predict() to use this model.")
            return detector
        else:
            print(f"\n❌ FAILED! Could not save the trained model.")
            return None
            
    except Exception as e:
        print(f"❌ TRAINING FAILED: {str(e)}")
        return None

def load_and_predict(model_file='fake_news_model.pkl'):
    """
    Load saved model and run prediction tests
    """
    print("🔍 LOADING SAVED MODEL FOR PREDICTIONS")
    print("=" * 50)
    
    # Initialize detector
    detector = FakeNewsDetector()
    
    # Try to load saved model
    if not detector.load_model(model_file):
        print("\n💡 No saved model found. Training a new one...")
        detector = train_and_save_model(model_file=model_file)
        if not detector:
            return None
    
    # Test predictions on sample articles
    print(f"\n🧪 TESTING PREDICTIONS:")
    print("=" * 50)
    
    test_articles = [
        {
            'text': "Scientists at Harvard University have published a groundbreaking study on renewable energy efficiency in the Journal of Clean Energy Research.",
            'expected': 'Real'
        },
        {
            'text': "SHOCKING: Local man discovers doctors hate this one weird trick that cures everything instantly without any medical treatment!",
            'expected': 'Fake'
        },
        {
            'text': "The stock market showed mixed results today with technology stocks leading gains while energy sector declined according to NYSE data.",
            'expected': 'Real'
        },
        {
            'text': "BREAKING: Aliens have been secretly controlling world governments for decades, leaked documents reveal shocking truth!",
            'expected': 'Fake'
        }
    ]
    
    correct_predictions = 0
    
    for i, article_data in enumerate(test_articles, 1):
        article = article_data['text']
        expected = article_data['expected']
        
        print(f"\n🔍 Test Article {i}:")
        print("-" * 35)
        print(f"Text: {article[:80]}...")
        
        result = detector.predict(article)
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
            continue
            
        prediction = result['prediction']
        confidence = result['confidence']
        
        # Check if prediction matches expected
        is_correct = prediction == expected
        if is_correct:
            correct_predictions += 1
        
        print(f"🎯 Prediction: {prediction} {'✅' if is_correct else '❌'}")
        print(f"📊 Confidence: {confidence:.4f}")
        print(f"🔴 Fake Probability: {result['fake_probability']:.4f}")
        print(f"🟢 Real Probability: {result['real_probability']:.4f}")
        
        # Provide interpretation
        confidence_level = "High" if confidence > 0.8 else "Medium" if confidence > 0.6 else "Low"
        print(f"📈 Confidence Level: {confidence_level}")
    
    print(f"\n📊 TEST RESULTS SUMMARY:")
    print("-" * 30)
    print(f"✅ Correct Predictions: {correct_predictions}/{len(test_articles)}")
    print(f"🎯 Test Accuracy: {(correct_predictions/len(test_articles))*100:.1f}%")
    
    return detector

def interactive_prediction_mode(model_file='fake_news_model.pkl'):
    """
    Interactive mode for real-time news classification
    """
    print("🎮 INTERACTIVE FAKE NEWS DETECTION MODE")
    print("=" * 50)
    print("Enter news articles to classify in real-time!")
    print("Commands: 'quit'/'exit' to stop, 'help' for guidance")
    
    # Load model
    detector = FakeNewsDetector()
    if not detector.load_model(model_file):
        print("\n💡 No saved model found. Training a new one...")
        detector = train_and_save_model(model_file=model_file)
        if not detector:
            print("❌ Could not load or create a model. Exiting.")
            return
    
    print(f"\n✨ Model ready! Start entering news articles:")
    print("=" * 50)
    
    prediction_count = 0
    
    while True:
        try:
            print(f"\n📰 Enter news text (or command):")
            user_input = input(">>> ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print(f"\n👋 Session ended! Made {prediction_count} predictions.")
                print("Thank you for using Fake News Detection System!")
                break
            
            if user_input.lower() == 'help':
                print("\n💡 HELP:")
                print("- Enter any news article text to get classification")
                print("- Type 'quit' or 'exit' to stop")
                print("- Longer articles generally give better results")
                print("- The system analyzes language patterns and content structure")
                continue
            
            if not user_input:
                print("⚠️  Please enter some text to analyze.")
                continue
            
            if len(user_input) < 10:
                print("⚠️  Please enter a longer text for better accuracy.")
                continue
            
            # Make prediction
            print("\n🔄 Analyzing...")
            result = detector.predict(user_input)
            prediction_count += 1
            
            if 'error' in result:
                print(f"❌ Error: {result['error']}")
                continue
            
            print(f"\n📊 ANALYSIS RESULTS:")
            print("-" * 30)
            print(f"🎯 Classification: {result['prediction']}")
            print(f"📈 Confidence: {result['confidence']:.4f}")
            print(f"🔴 Fake Probability: {result['fake_probability']:.4f}")
            print(f"🟢 Real Probability: {result['real_probability']:.4f}")
            
            # Provide detailed interpretation
            confidence = result['confidence']
            if confidence > 0.9:
                conf_desc = "Very High - Very confident in prediction"
            elif confidence > 0.8:
                conf_desc = "High - Confident in prediction"
            elif confidence > 0.7:
                conf_desc = "Medium-High - Fairly confident"
            elif confidence > 0.6:
                conf_desc = "Medium - Somewhat confident"
            else:
                conf_desc = "Low - Uncertain, consider manual review"
            
            print(f"📝 Confidence Level: {conf_desc}")
            print(f"🤖 Model Used: {result.get('model_used', 'Unknown').replace('_', ' ').title()}")
            
        except KeyboardInterrupt:
            print(f"\n\n👋 Session ended! Made {prediction_count} predictions.")
            print("Thank you for using Fake News Detection System!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {str(e)}")

def main():
    """
    Main function with comprehensive menu system
    """
    print("🚀 FAKE NEWS DETECTION SYSTEM")
    print("=" * 60)
    print("Advanced AI-powered system to detect fake vs real news")
    print("Powered by Machine Learning and Natural Language Processing")
    print("=" * 60)
    
    while True:
        print(f"\n📋 MAIN MENU:")
        print("=" * 30)
        print("1. 🏋️  Train New Model")
        print("2. 🔍 Load Model & Test")  
        print("3. 🎮 Interactive Mode")
        print("4. ℹ️  System Information")
        print("5. 🚪 Exit")
        print("-" * 30)
        
        try:
            choice = input("Select option (1-5): ").strip()
            
            if choice == '1':
                print("\n" + "="*60)
                data_file = input("Enter CSV file path (or press Enter for sample data): ").strip()
                model_file = input("Enter model save name (or press Enter for default): ").strip()
                
                if not data_file:
                    data_file = None
                if not model_file:
                    model_file = 'fake_news_model.pkl'
                
                train_and_save_model(data_file, model_file)
                
            elif choice == '2':
                print("\n" + "="*60)
                model_file = input("Enter model file path (or press Enter for default): ").strip()
                if not model_file:
                    model_file = 'fake_news_model.pkl'
                    
                load_and_predict(model_file)
                
            elif choice == '3':
                print("\n" + "="*60)
                model_file = input("Enter model file path (or press Enter for default): ").strip()
                if not model_file:
                    model_file = 'fake_news_model.pkl'
                    
                interactive_prediction_mode(model_file)
                
            elif choice == '4':
                print(f"\n📋 SYSTEM INFORMATION:")
                print("=" * 40)
                print("🔬 Technology Stack:")
                print("   - Machine Learning: Scikit-learn")
                print("   - NLP Processing: NLTK")
                print("   - Algorithms: Logistic Regression, Naive Bayes, Random Forest")
                print("   - Text Processing: TF-IDF Vectorization")
                print("\n📊 Features:")
                print("   - Multi-model ensemble training")
                print("   - Advanced text preprocessing")
                print("   - Real-time prediction capability")
                print("   - Model persistence and loading")
                print("   - Interactive prediction mode")
                print("\n📁 Default Files:")
                print("   - Model: fake_news_model.pkl")
                print("   - Data: CSV with 'text' and 'label' columns")
                
            elif choice == '5':
                print("\n👋 Thank you for using Fake News Detection System!")
                print("🌟 Stay informed, stay critical!")
                break
                
            else:
                print("⚠️  Invalid choice. Please enter 1, 2, 3, 4, or 5.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print("Please try again.")

# Quick utility functions for advanced users
def quick_train(data_file=None):
    """Quick function to train and save a model"""
    print("⚡ QUICK TRAIN MODE")
    return train_and_save_model(data_file)

def quick_predict(text, model_file='fake_news_model.pkl'):
    """Quick function to load model and predict single text"""
    detector = FakeNewsDetector()
    if detector.load_model(model_file):
        return detector.predict(text)
    else:
        print("❌ Could not load model. Please train a model first.")
        return None

def batch_predict(texts, model_file='fake_news_model.pkl'):
    """Predict on multiple texts at once"""
    detector = FakeNewsDetector()
    if not detector.load_model(model_file):
        print("❌ Could not load model. Please train a model first.")
        return None
    
    results = []
    print(f"📊 Processing {len(texts)} articles...")
    
    for i, text in enumerate(texts, 1):
        print(f"Processing {i}/{len(texts)}...", end='\r')
        result = detector.predict(text)
        results.append(result)
    
    print(f"\n✅ Completed batch prediction on {len(texts)} articles")
    return results

# Example usage and documentation
if __name__ == "__main__":
    main()
