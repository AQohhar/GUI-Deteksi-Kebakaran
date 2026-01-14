import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os
import threading
import time
from datetime import datetime
import json

class ForestFirePredictionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🔥 Forest Fire Detection System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#1a1a2e')
        
        # Model variables
        self.model = None
        self.model_loaded = False
        self.current_image = None
        self.current_image_path = None
        self.prediction_history = []
        
        # Create main interface
        self.create_widgets()
        self.setup_model_architecture()
        
    def create_widgets(self):
        # Header with gradient effect
        header_frame = tk.Frame(self.root, bg='#16213e', height=100)
        header_frame.pack(fill='x', padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        # Title with modern styling
        title_container = tk.Frame(header_frame, bg='#16213e')
        title_container.pack(expand=True, fill='both')
        
        title_label = tk.Label(title_container, text="🔥 FOREST FIRE", 
                              font=('Arial', 28, 'bold'), fg='#ff6b6b', bg='#16213e')
        title_label.pack(pady=(15, 0))
        
        subtitle_label = tk.Label(title_container, text="AI Detection System", 
                                 font=('Arial', 14), fg='#4ecdc4', bg='#16213e')
        subtitle_label.pack()
        
        # Status indicator with modern design
        status_container = tk.Frame(header_frame, bg='#16213e')
        status_container.pack(side='right', padx=30, pady=20)
        
        self.status_indicator = tk.Label(status_container, text="●", 
                                        font=('Arial', 20), fg='#e74c3c', bg='#16213e')
        self.status_indicator.pack()
        
        self.status_label = tk.Label(status_container, text="Model Not Loaded", 
                                    font=('Arial', 10, 'bold'), fg='#bdc3c7', bg='#16213e')
        self.status_label.pack()
        
        # Main content area with modern card design
        main_frame = tk.Frame(self.root, bg='#1a1a2e')
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Left panel - Image area
        left_panel = tk.Frame(main_frame, bg='#0f3460', relief='flat', bd=0)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Model loading section with modern card
        model_card = tk.Frame(left_panel, bg='#16213e', relief='flat', bd=0)
        model_card.pack(fill='x', padx=20, pady=20)
        
        model_title = tk.Label(model_card, text="🤖 AI Model", 
                              font=('Arial', 16, 'bold'), fg='#4ecdc4', bg='#16213e')
        model_title.pack(pady=(15, 10))
        
        model_btn_frame = tk.Frame(model_card, bg='#16213e')
        model_btn_frame.pack(pady=(0, 15))
        
        # Modern buttons with hover effects
        self.load_btn = tk.Button(model_btn_frame, text="📁 Load Model", 
                                 command=self.load_model_weights,
                                 bg='#4ecdc4', fg='white', font=('Arial', 11, 'bold'),
                                 relief='flat', padx=20, pady=10, cursor='hand2')
        self.load_btn.pack(side='left', padx=5)
        
        self.default_btn = tk.Button(model_btn_frame, text="🏗️ Use Default", 
                                    command=self.load_default_model,
                                    bg='#45b7d1', fg='white', font=('Arial', 11, 'bold'),
                                    relief='flat', padx=20, pady=10, cursor='hand2')
        self.default_btn.pack(side='left', padx=5)
        
        # Image prediction area with modern design
        image_card = tk.Frame(left_panel, bg='#16213e', relief='flat', bd=0)
        image_card.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        
        image_title = tk.Label(image_card, text="🖼️ Image Analysis", 
                              font=('Arial', 16, 'bold'), fg='#4ecdc4', bg='#16213e')
        image_title.pack(pady=(15, 10))
        
        # Image controls with modern styling
        img_controls = tk.Frame(image_card, bg='#16213e')
        img_controls.pack(pady=(0, 15))
        
        self.select_btn = tk.Button(img_controls, text="📷 Select Image", 
                                   command=self.select_image,
                                   bg='#ff6b6b', fg='white', font=('Arial', 12, 'bold'),
                                   relief='flat', padx=25, pady=12, cursor='hand2')
        self.select_btn.pack(side='left', padx=5)
        
        self.predict_btn = tk.Button(img_controls, text="🔍 Analyze", 
                                    command=self.predict_image,
                                    bg='#f39c12', fg='white', font=('Arial', 12, 'bold'),
                                    relief='flat', padx=25, pady=12, cursor='hand2')
        self.predict_btn.pack(side='left', padx=5)
        
        self.clear_btn = tk.Button(img_controls, text="🗑️ Clear", 
                                  command=self.clear_image,
                                  bg='#95a5a6', fg='white', font=('Arial', 12, 'bold'),
                                  relief='flat', padx=25, pady=12, cursor='hand2')
        self.clear_btn.pack(side='left', padx=5)
        
        # Image display area with modern frame
        self.image_display_frame = tk.Frame(image_card, bg='#0f3460', relief='flat', bd=2)
        self.image_display_frame.pack(fill='both', expand=True, padx=15, pady=(0, 15))
        
        self.image_label = tk.Label(self.image_display_frame, 
                                   text="🖼️\n\nDrop your image here\nor click 'Select Image'", 
                                   font=('Arial', 14), bg='#0f3460', fg='#7f8c8d',
                                   justify='center')
        self.image_label.pack(expand=True)
        
        # Right panel - Results with modern design
        right_panel = tk.Frame(main_frame, bg='#16213e', relief='flat', bd=0, width=400)
        right_panel.pack(side='right', fill='both', padx=(10, 0))
        right_panel.pack_propagate(False)
        
        # Results header
        results_title = tk.Label(right_panel, text="🎯 Analysis Results", 
                                font=('Arial', 18, 'bold'), fg='#4ecdc4', bg='#16213e')
        results_title.pack(pady=(20, 15))
        
        # Prediction result with modern styling
        self.result_container = tk.Frame(right_panel, bg='#0f3460', relief='flat', bd=0)
        self.result_container.pack(fill='x', padx=20, pady=10)
        
        self.prediction_label = tk.Label(self.result_container, text="🤔 Waiting for analysis...", 
                                        font=('Arial', 16, 'bold'), bg='#0f3460', fg='#bdc3c7',
                                        pady=20)
        self.prediction_label.pack()
        
        self.confidence_label = tk.Label(self.result_container, text="", 
                                        font=('Arial', 12), bg='#0f3460', fg='#95a5a6')
        self.confidence_label.pack(pady=(0, 10))
        
        # Confidence visualization with modern progress bars
        confidence_frame = tk.Frame(right_panel, bg='#16213e')
        confidence_frame.pack(fill='x', padx=20, pady=10)
        
        # Fire probability
        fire_label_frame = tk.Frame(confidence_frame, bg='#16213e')
        fire_label_frame.pack(fill='x', pady=(0, 5))
        
        tk.Label(fire_label_frame, text="🔥 Fire Probability", 
                font=('Arial', 11, 'bold'), bg='#16213e', fg='#ff6b6b').pack(side='left')
        
        self.fire_percentage = tk.Label(fire_label_frame, text="0%", 
                                       font=('Arial', 11, 'bold'), bg='#16213e', fg='#ff6b6b')
        self.fire_percentage.pack(side='right')
        
        self.fire_progress = ttk.Progressbar(confidence_frame, length=350, mode='determinate',
                                           style='Fire.Horizontal.TProgressbar')
        self.fire_progress.pack(fill='x', pady=(0, 10))
        
        # No fire probability
        nofire_label_frame = tk.Frame(confidence_frame, bg='#16213e')
        nofire_label_frame.pack(fill='x', pady=(0, 5))
        
        tk.Label(nofire_label_frame, text="✅ Safe Probability", 
                font=('Arial', 11, 'bold'), bg='#16213e', fg='#2ecc71').pack(side='left')
        
        self.nofire_percentage = tk.Label(nofire_label_frame, text="0%", 
                                         font=('Arial', 11, 'bold'), bg='#16213e', fg='#2ecc71')
        self.nofire_percentage.pack(side='right')
        
        self.nofire_progress = ttk.Progressbar(confidence_frame, length=350, mode='determinate',
                                             style='Safe.Horizontal.TProgressbar')
        self.nofire_progress.pack(fill='x', pady=(0, 15))
        
        # Prediction history with modern design
        history_title = tk.Label(right_panel, text="📊 Recent Analysis", 
                                font=('Arial', 14, 'bold'), fg='#4ecdc4', bg='#16213e')
        history_title.pack(pady=(20, 10))
        
        # History controls
        history_controls = tk.Frame(right_panel, bg='#16213e')
        history_controls.pack(fill='x', padx=20, pady=(0, 10))
        
        self.export_btn = tk.Button(history_controls, text="📋 Export", 
                                   command=self.export_history,
                                   bg='#16a085', fg='white', font=('Arial', 9, 'bold'),
                                   relief='flat', padx=15, pady=5, cursor='hand2')
        self.export_btn.pack(side='left')
        
        self.clear_history_btn = tk.Button(history_controls, text="🗑️ Clear", 
                                          command=self.clear_history,
                                          bg='#c0392b', fg='white', font=('Arial', 9, 'bold'),
                                          relief='flat', padx=15, pady=5, cursor='hand2')
        self.clear_history_btn.pack(side='right')
        
        # History display with modern scrollable area
        history_frame = tk.Frame(right_panel, bg='#0f3460', relief='flat', bd=0)
        history_frame.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        
        self.history_text = tk.Text(history_frame, height=12, font=('Consolas', 9), 
                                   bg='#0f3460', fg='#ecf0f1', relief='flat', bd=0,
                                   selectbackground='#34495e', insertbackground='#ecf0f1')
        
        history_scrollbar = ttk.Scrollbar(history_frame, orient='vertical', 
                                         command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=history_scrollbar.set)
        
        self.history_text.pack(side='left', fill='both', expand=True, padx=10, pady=10)
        history_scrollbar.pack(side='right', fill='y', pady=10)
        
        # Statistics at bottom
        self.stats_label = tk.Label(right_panel, text="📈 Total: 0 | 🔥 Fire: 0 | ✅ Safe: 0", 
                                   font=('Arial', 10), bg='#16213e', fg='#95a5a6')
        self.stats_label.pack(pady=(0, 15))
        
        # Configure modern progress bar styles
        self.configure_styles()
        
        # Add hover effects to buttons
        self.add_hover_effects()
        
    def configure_styles(self):
        """Configure modern styles for progress bars"""
        style = ttk.Style()
        
        # Fire progress bar style
        style.configure('Fire.Horizontal.TProgressbar',
                       background='#ff6b6b',
                       troughcolor='#2c3e50',
                       borderwidth=0,
                       lightcolor='#ff6b6b',
                       darkcolor='#ff6b6b')
        
        # Safe progress bar style
        style.configure('Safe.Horizontal.TProgressbar',
                       background='#2ecc71',
                       troughcolor='#2c3e50',
                       borderwidth=0,
                       lightcolor='#2ecc71',
                       darkcolor='#2ecc71')
    
    def add_hover_effects(self):
        """Add hover effects to buttons"""
        def on_enter(event, color):
            event.widget.config(bg=color)
        
        def on_leave(event, original_color):
            event.widget.config(bg=original_color)
        
        # Button hover effects
        buttons = [
            (self.load_btn, '#4ecdc4', '#3db8b8'),
            (self.default_btn, '#45b7d1', '#3498db'),
            (self.select_btn, '#ff6b6b', '#e74c3c'),
            (self.predict_btn, '#f39c12', '#e67e22'),
            (self.clear_btn, '#95a5a6', '#7f8c8d'),
            (self.export_btn, '#16a085', '#138d75'),
            (self.clear_history_btn, '#c0392b', '#a93226')
        ]
        
        for btn, original, hover in buttons:
            btn.bind("<Enter>", lambda e, c=hover: on_enter(e, c))
            btn.bind("<Leave>", lambda e, c=original: on_leave(e, c))
    
    def setup_model_architecture(self):
        """Setup the model architecture"""
        try:
            tf.keras.backend.clear_session()
            
            base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
            base_model.trainable = True
            for layer in base_model.layers[:-30]:
                layer.trainable = False
            
            x = base_model.output
            x = GlobalAveragePooling2D()(x)
            x = Dropout(0.4)(x)
            predictions = Dense(2, activation='softmax', name='predictions')(x)
            
            self.model = Model(inputs=base_model.input, outputs=predictions)
            self.model.compile(
                optimizer=Adam(learning_rate=0.00001),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            print("✅ Model architecture created successfully")
            
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to create model: {str(e)}")
    
    def load_model_weights(self):
        """Load pre-trained model weights"""
        weights_file = filedialog.askopenfilename(
            title="Select Model Weights File",
            filetypes=[("H5 files", "*.h5"), ("Weights files", "*.weights.h5"), ("All files", "*.*")]
        )
        
        if weights_file:
            try:
                self.model.load_weights(weights_file)
                self.model_loaded = True
                self.status_indicator.config(fg='#2ecc71')
                self.status_label.config(text="Model Ready ✅", fg='#2ecc71')
                
                messagebox.showinfo("Success", 
                                  f"🎉 Model loaded successfully!\n\n" +
                                  f"📁 File: {os.path.basename(weights_file)}\n" +
                                  f"🚀 Ready for fire detection!")
                
            except Exception as e:
                messagebox.showerror("Error", f"❌ Failed to load model:\n{str(e)}")
    
    def load_default_model(self):
        """Load default model"""
        try:
            self.model_loaded = True
            self.status_indicator.config(fg='#f39c12')
            self.status_label.config(text="Default Model ⚠️", fg='#f39c12')
            
            messagebox.showwarning("Default Model", 
                                 "🔧 Using default ImageNet model.\n\n" +
                                 "⚠️ This is NOT fine-tuned for fire detection.\n" +
                                 "📁 Load trained weights for accurate results.")
            
        except Exception as e:
            messagebox.showerror("Error", f"❌ Failed to setup model:\n{str(e)}")
    
    def select_image(self):
        """Select an image for prediction"""
        file_path = filedialog.askopenfilename(
            title="Select Image for Fire Detection",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.current_image_path = file_path
                self.load_and_display_image(file_path)
                
            except Exception as e:
                messagebox.showerror("Error", f"❌ Failed to load image:\n{str(e)}")
    
    def load_and_display_image(self, image_path):
        """Load and display image"""
        try:
            image = Image.open(image_path)
            self.current_image = image.copy()
            
            # Calculate display size
            display_width = 500
            display_height = 400
            
            img_width, img_height = image.size
            scale = min(display_width/img_width, display_height/img_height)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            display_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(display_image)
            
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo
            
            # Reset prediction display
            self.prediction_label.config(text="🤔 Ready for analysis...", fg='#bdc3c7')
            self.confidence_label.config(text=f"📁 {os.path.basename(image_path)}")
            
        except Exception as e:
            raise Exception(f"Failed to load image: {str(e)}")
    
    def preprocess_image(self, image):
        """Preprocess image for model"""
        try:
            image_resized = image.resize((224, 224), Image.Resampling.LANCZOS)
            img_array = np.array(image_resized)
            
            if len(img_array.shape) == 2:
                img_array = np.stack([img_array] * 3, axis=-1)
            elif img_array.shape[-1] == 4:
                img_array = img_array[:, :, :3]
            
            img_array = img_array.astype(np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)
            
            return img_batch
            
        except Exception as e:
            raise Exception(f"Failed to preprocess image: {str(e)}")
    
    def predict_image(self):
        """Predict the current image"""
        if not self.model_loaded:
            messagebox.showwarning("No Model", "🤖 Please load a model first!")
            return
        
        if self.current_image is None:
            messagebox.showwarning("No Image", "🖼️ Please select an image first!")
            return
        
        try:
            # Show loading animation
            self.prediction_label.config(text="🔄 Analyzing...", fg='#f39c12')
            self.confidence_label.config(text="Processing image...")
            self.root.update()
            
            # Preprocess and predict
            processed_image = self.preprocess_image(self.current_image)
            start_time = time.time()
            predictions = self.model.predict(processed_image, verbose=0)
            prediction_time = time.time() - start_time
            
            # Get results
            fire_prob = float(predictions[0][0])
            nofire_prob = float(predictions[0][1])
            
            # Determine prediction with modern styling
            if fire_prob > nofire_prob:
                prediction = "🔥 FIRE DETECTED!"
                confidence = fire_prob
                color = '#e74c3c'
                bg_color = '#2c1810'
            else:
                prediction = "✅ SAFE - NO FIRE"
                confidence = nofire_prob
                color = '#27ae60'
                bg_color = '#1a2f1a'
            
            # Update display with animation effect
            self.result_container.config(bg=bg_color)
            self.prediction_label.config(text=prediction, fg=color, bg=bg_color)
            self.confidence_label.config(text=f"Confidence: {confidence:.1%} | Time: {prediction_time:.2f}s", 
                                       bg=bg_color)
            
            # Update progress bars with animation
            self.animate_progress_bars(fire_prob, nofire_prob)
            
            # Add to history
            self.add_to_history(prediction, confidence, fire_prob, nofire_prob, prediction_time)
            self.update_statistics()
            
        except Exception as e:
            self.prediction_label.config(text="❌ Analysis Failed", fg='#e74c3c')
            self.confidence_label.config(text="")
            messagebox.showerror("Error", f"❌ Prediction failed:\n{str(e)}")
    
    def animate_progress_bars(self, fire_prob, nofire_prob):
        """Animate progress bars"""
        def animate(current_fire, current_nofire, target_fire, target_nofire, step):
            if step < 20:
                # Smooth animation
                current_fire += (target_fire - current_fire) * 0.2
                current_nofire += (target_nofire - current_nofire) * 0.2
                
                self.fire_progress['value'] = current_fire * 100
                self.nofire_progress['value'] = current_nofire * 100
                
                self.fire_percentage.config(text=f"{current_fire:.1%}")
                self.nofire_percentage.config(text=f"{current_nofire:.1%}")
                
                self.root.after(50, lambda: animate(current_fire, current_nofire, 
                                                  target_fire, target_nofire, step + 1))
            else:
                # Final values
                self.fire_progress['value'] = fire_prob * 100
                self.nofire_progress['value'] = nofire_prob * 100
                self.fire_percentage.config(text=f"{fire_prob:.1%}")
                self.nofire_percentage.config(text=f"{nofire_prob:.1%}")
        
        animate(0, 0, fire_prob, nofire_prob, 0)
    
    def add_to_history(self, prediction, confidence, fire_prob, nofire_prob, pred_time):
        """Add prediction to history"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        file_name = os.path.basename(self.current_image_path) if self.current_image_path else "Unknown"
        
        history_entry = {
            'timestamp': timestamp,
            'file': file_name,
            'prediction': prediction,
            'confidence': confidence,
            'fire_prob': fire_prob,
            'nofire_prob': nofire_prob,
            'time': pred_time
        }
        
        self.prediction_history.append(history_entry)
        
        # Format for display with colors
        status_icon = "🔥" if "FIRE" in prediction else "✅"
        confidence_bar = "█" * int(confidence * 10) + "░" * (10 - int(confidence * 10))
        
        history_line = f"[{timestamp}] {status_icon} {file_name[:15]:<15} {confidence:.0%} {confidence_bar}\n"
        
        self.history_text.insert(tk.END, history_line)
        self.history_text.see(tk.END)
    
    def update_statistics(self):
        """Update prediction statistics"""
        total = len(self.prediction_history)
        fire_count = sum(1 for h in self.prediction_history if "FIRE" in h['prediction'])
        safe_count = total - fire_count
        
        self.stats_label.config(text=f"📈 Total: {total} | 🔥 Fire: {fire_count} | ✅ Safe: {safe_count}")
    
    def clear_image(self):
        """Clear current image"""
        self.current_image = None
        self.current_image_path = None
        
        self.image_label.config(image="", text="🖼️\n\nDrop your image here\nor click 'Select Image'")
        self.image_label.image = None
        
        # Reset displays
        self.result_container.config(bg='#0f3460')
        self.prediction_label.config(text="🤔 Waiting for analysis...", fg='#bdc3c7', bg='#0f3460')
        self.confidence_label.config(text="", bg='#0f3460')
        self.fire_progress['value'] = 0
        self.nofire_progress['value'] = 0
        self.fire_percentage.config(text="0%")
        self.nofire_percentage.config(text="0%")
    
    def clear_history(self):
        """Clear prediction history"""
        if messagebox.askyesno("Clear History", "🗑️ Clear all analysis history?"):
            self.prediction_history.clear()
            self.history_text.delete(1.0, tk.END)
            self.update_statistics()
    
    def export_history(self):
        """Export prediction history"""
        if not self.prediction_history:
            messagebox.showwarning("No History", "📊 No analysis history to export!")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save Analysis History",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                if file_path.endswith('.json'):
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(self.prediction_history, f, indent=2, ensure_ascii=False)
                else:
                    import csv
                    with open(file_path, 'w', newline='', encoding='utf-8') as f:
                        fieldnames = ['timestamp', 'file', 'prediction', 'confidence', 
                                    'fire_prob', 'nofire_prob', 'time']
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        for entry in self.prediction_history:
                            writer.writerow(entry)
                
                messagebox.showinfo("Export Complete", f"📁 History exported to:\n{file_path}")
                
            except Exception as e:
                messagebox.showerror("Export Error", f"❌ Failed to export:\n{str(e)}")

def main():
    root = tk.Tk()
    app = ForestFirePredictionGUI(root)
    
    # Center window on screen
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    root.mainloop()

if __name__ == "__main__":
    main()