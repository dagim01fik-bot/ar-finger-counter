import cv2
import time
import os
import HandTrackingModule as htm

def main():
    wCam, hCam = 640, 480
    cap = cv2.VideoCapture(0)
    cap.set(3, wCam)
    cap.set(4, hCam)

    pTime = 0
    detector = htm.HandDetector(detectionCon=0.75)

    tipIds = [4, 8, 12, 16, 20]

    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = detector.findHands(img)
        # We need to get positions for all hands. 
        # The current findPosition implementation in HandTrackingModule assumes single hand if handNo is passed.
        # But we need to iterate. 
        # Let's get hand types first.
        handTypes = detector.getHandType()
        
        totalFingers = 0
        
        if len(handTypes) > 0:
            for i, handType in enumerate(handTypes):
                lmList, bbox = detector.findPosition(img, handNo=i, draw=False)
                
                if len(lmList) != 0:
                    fingers = []

                    # Calculate a dynamic threshold for thumb based on hand size
                    # We can use distance between Index MCP (5) and Pinky MCP (17) as palm width reference
                    # Or simply Wrist (0) to Index MCP (5).
                    # Let's use x-coordinates difference of 5 and 17 roughly?
                    # Better: Distance between 5 and 17.
                    # Simple heuristic: x-distance between 5 and 17 usually robust for font/back hands.
                    # But fingers can be close.
                    # Let's just use a fixed small pixel value? No, bad for distance.
                    # Let's use: scale = abs(lmList[5][1] - lmList[17][1]) / 5?
                    # Or just simple check: "Tip must be significantly past the IP joint"
                    
                    # Robust method: Check if Thumb Tip is "far enough" from IP joint in the correct direction.
                    # Hand width estimation (approximate)
                    hand_scale = abs(lmList[5][1] - lmList[17][1]) 
                    thumb_threshold = hand_scale * 0.1 # 10% of palm width
                    
                    # Robust method: Check if Thumb Tip is "far enough" from IP joint in the correct direction.
                    # We can determine orientation (Palm vs Back) and handedness implicitly by checking 
                    # relation between Index MCP (5) and Pinky MCP (17).
                    
                    # If x(5) < x(17): Hand is oriented such that Thumb is on the Left (e.g. Right Palm or Left Back).
                    # If x(5) > x(17): Hand is oriented such that Thumb is on the Right (e.g. Right Back or Left Palm).
                    
                    if lmList[5][1] < lmList[17][1]:
                         # Thumb on Left
                         # Open if Tip < IP - threshold (further left)
                         if lmList[tipIds[0]][1] < lmList[tipIds[0] - 1][1] - thumb_threshold:
                             fingers.append(1)
                         else:
                             fingers.append(0)
                    else:
                         # Thumb on Right
                         # Open if Tip > IP + threshold (further right)
                         if lmList[tipIds[0]][1] > lmList[tipIds[0] - 1][1] + thumb_threshold:
                             fingers.append(1)
                         else:
                             fingers.append(0)

                    # 4 Fingers
                    for id in range(1, 5):
                        if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2]:
                            fingers.append(1)
                        else:
                            fingers.append(0)
                    
                    totalFingers += fingers.count(1)

            # Display AR
            cv2.rectangle(img, (20, 225), (170, 425), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, str(totalFingers), (45, 375), cv2.FONT_HERSHEY_PLAIN,
                        10, (255, 0, 0), 25)

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, f'FPS: {int(fps)}', (400, 70), cv2.FONT_HERSHEY_PLAIN,
                    3, (255, 0, 0), 3)

        cv2.imshow("Image", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
