import cv2

print("Testing camera access...")

# Try to open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera could not be opened")
else:
    print("✅ Camera opened successfully")
    
    # Try to read a frame
    ret, frame = cap.read()
    
    if ret:
        print(f"✅ Frame read successfully! Size: {frame.shape}")
        # Save the frame to check it
        cv2.imwrite('test_frame.jpg', frame)
        print("✅ Saved test frame as 'test_frame.jpg' - check if it's black or has image")
    else:
        print("❌ Could not read frame from camera")

cap.release()
print("\nDone! Check test_frame.jpg file")