# Stories written on the chips

Greedy decoding, 8-bit block-float weights, four Blackhole chips, 128 streams at once. Nothing is cherry-picked:
these are the first 32 streams of each run. The prompt is the first 12 tokens of a held-out TinyStories story.

## 1. "Once upon a time, there was a little girl named Sue"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Sue loved to play with her toys. One day, she found a big box in her room. She was very excited to see what was inside. Sue opened the box and found a big, red ball. She was so happy and started to play with it. She threw the ball up in the air and caught it. Sue was having so much fun. But then, something unexpected happened. The ball started to talk! It said, "Hello, Sue! I am a magic ball. I can make your wishes come true." Sue was very surprised but happy. She wished for a big ice cream cone. The magic ball made her wish come true, and Sue had a great day with her new magic ball.

**Normal 16-layer model** (about 34,000 tok/s)

> . Sue loved to play with her toys. One day, she found a big box in her room. She was very happy and wanted to see what was inside. Sue opened the box and found a big, red ball. She was so excited to play with it. She threw the ball up in the air and caught it. But then, something unexpected happened. The ball started to grow bigger and bigger! Sue was scared and didn't know what to do. She tried to stop the ball, but it was too big. The ball got so big that it filled the whole room. Sue was very sad and cried. She wished she had not played with the big ball.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Sue loved to play with her toys. One day,. One day, Sue found a big box in her room. She was very. Sue was very curious about what was the box and found. Sue opened the. She opened the box and saw a a big, red. She was very and started to play with it. But. She threw it and it made a. Sue was very surprised. She did to play with the. Sue's mom. Sue's mom came into the room. She saw the. She told Sue. She told Sue that the ball was toy. Sue was. Sue was sad. Sue was happy. She played with. She played with.

## 2. "Once upon a time, there was a big, impressive bridge"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . On the bridge, there was a small house. In the house, there was a boy named Tim. Tim liked to play with his toy car. One day, Tim saw a big tree. He wanted to climb the tree. Tim put his toy car on the tree. He climbed up and up. He was very happy. But then, something unexpected happened. The tree started to shake. Tim was scared. He did not know what was happening. Then, the tree started to shake. Tim was scared. He did not know what to do. Then, the tree stopped. The tree was not a tree at all. It was a big, friendly dog! The dog wagged its tail and licked Tim's face. Tim laughed and played with the dog. They became best friends.

**Normal 16-layer model** (about 34,000 tok/s)

> . It was very long and strong. Many people liked to walk on the bridge. One day, a little boy named Tim wanted to go to the other side of the bridge. He asked his mom, "Can I go to the other side?" His mom said, "Yes, but be careful." Tim walked to the bridge and saw a big, friendly dog. The dog wagged its tail and barked. Tim was happy to see the dog. He said, "Hi, dog! Do you want to play?" The dog barked again and ran to Tim. They played together all day. Tim and the dog became best friends. They had lots of fun on the impressive bridge.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . It was very, there was a. Many animals lived. One day, a little bird came to the bridge.. The bird was. The bird was sad. The bird bird saw a big. The bird saw The bird said, "Why are you sad?" The bird The bird said, "I am sad. I cannot find find my way home The bird wanted to bird. The bird wanted to help. bird. The bird "I will help bird. The bird is in the tree." The bird and bird went on a bird was happy. They walked and walked the bird's home bird's home.. The bird was happy. The bird bird said, ".

## 3. "Once upon a time, there was a brown dog named Max"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Max loved to play with his ball. One day, Max saw a big tree with a lot of leaves. He wanted to play with the leaves, so he ran to the tree. Max started to scatter the leaves with his paws. He was having so much fun. But then, something unexpected happened. A little bird flew down and took the leaves away. Max was sad, but he did not give up. He looked around and saw a big, friendly dog. The dog had a ball in its mouth. Max was happy to find a new friend. They played together and had lots of fun.

**Normal 16-layer model** (about 34,000 tok/s)

> . Max loved to play with his ball. One day, Max saw a big tree with a hole in it. He thought it would be fun to put his ball in the hole. Max put his ball in the hole and went to play. But when he came back, his ball was gone! Max was sad and looked everywhere for his ball. He asked his friend, a little bird, "Have you seen my ball?" The bird said, "No, but I will help you find it." They looked and looked, but they could not find the ball. Then, they saw a big dog with the ball in his mouth. The big dog said, "I found this ball, but I will give it back if you give me a treat." Max and the bird gave the dog a treat, and he gave them the ball. They all played together and had a fun day.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Max loved to play with his ball. One day,, Max saw a big ball. He. He wanted to. Max wanted to. Max wanted to play with the ball. He tried to. He tried to. Max was sad. He did not. He wanted to. Max was sad. Max was sad. He wanted to. He wanted to. He saw a. Max was sad. Max went home. He wanted to. Max had an. Max was happy. He played with ball. Max was. Max was happy. Max was happy.

## 4. "Once upon a time, there was a little girl named Mia"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Mia loved to play with her toys and have fun. One day, Mia found a big box in her room. She was very excited to see what was inside. Mia opened the box and found a big, red ball. She was so happy and wanted to play with it. But her mom said, "No, Mia, you must not play with the ball. It is not safe." Mia was sad, but she listened to her mom. She played with her ball and had lots of fun. Later, Mia's mom came into the room and saw the big, red ball. She said, "Mia, you should not play with the ball. It is not safe." Mia felt sad and said, "I am sorry, Mom. I will listen to you next time." From that day on, Mia always listened to her mom and played with her toys.

**Normal 16-layer model** (about 34,000 tok/s)

> . Mia loved to play with her toys. One day, she found a big box in her room. She was very happy and excited. Mia opened the box and saw a pretty dress inside. She put on the dress and felt very happy. Mia wanted to show her mom the dress. She ran to the kitchen where her mom was making a cake. "Mom, look at my new dress!" Mia said. Her mom smiled and said, "Wow, Mia! That is a very pretty dress. You look so nice in it." Mia felt proud and happy. She played with her toys all day long.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Mia loved to play with her toys. One day,. One day, Mia found a big box in her room. She was very. Mia was very excited. Mia opened the box and found. Mia opened the. She opened the box and saw many a big, red. She was very. She played with the ball all day. But then,, Mia's mom. Mia was very tired. She wanted not want to play. Mia's mom. Mia's mom said, "M. She said,. Mia was sad. Mia was sad. She wanted to her mom was right. She said,.

## 5. "Once upon a time, there was a little bulb. This"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> bulb was very special. It was a special bulb. It could talk and help people. One day, a little girl named Lily came to the garden. She saw the bulb and said, "Hello, little bulb! I want to be your friend." The bulb was happy to have a friend. They played together every day. The bulb was very happy to have a friend. One day, the bulb said, "Lily, I have a secret. I am not just a bulb. I am a magic bulb. I can make your wishes come true." Lily was very surprised. She asked the bulb to make her wish come true. The bulb made her wish come true. Now, Lily and the bulb were best friends, and they played together every day.

**Normal 16-layer model** (about 34,000 tok/s)

> bulb was very sad because it was all alone. It wanted to find a friend to play with. One day, the bulb saw a big tree. The tree was very tall and had many leaves. The bulb thought, "Maybe I can find a friend in the tree." The bulb went to the tree and said, "Hello, tree! Can I be your friend?" The tree said, "Yes, little bulb! I would love to be your friend." The bulb was very happy. It played with the tree all day long. They had so much fun together. The bulb was not sad anymore. It had found a friend in the tree. And they lived happily ever after.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> bulb was very special. It was very. It was a. The bulb was very happy. One. One day,. One day,. One day, the bulb saw a. The bulb was bulb was sad.. The bulb was sad. The bulb wanted to help the. The bulb wanted. The bulb said, "I will help you." The bulb was happy.. The bulb was happy. The bulb bulb and the bulb. The bulb was. The bulb was happy too. They and the bulb were.

## 6. "Once upon a time, there was a little boy named Tom"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Tom loved to play with his toy cars. One day, he found a big box in his room. He was very excited to see what was inside. Tom opened the box and found a new toy car inside. He was so happy and played with it all day. But then, something unexpected happened. The toy car started to move on its own! Tom was very surprised. He didn't know what to do. He looked around and saw that the toy car was not moving. It was a magic car! The car took Tom on a fun ride around the park. They had so much fun together. When it was time to go home, Tom knew he had to go back home. He said goodbye to the magic car and went back to his room. Tom knew that the magic car was a magic car, and he would always remember the day he found the magic car.

**Normal 16-layer model** (about 34,000 tok/s)

> . Tom loved to play with his toy cars. One day, he found a big, shiny car in his toy box. It was a new car, and he was very happy. Tom wanted to show his new car to his friend, Sam. He went to Sam's house and said, "Look at my new car! It's so shiny and new!" Sam looked at the car and said, "Wow! That's a nice car. Can I play with it too?" Tom said, "Yes, we can play together." Tom and Sam played with the car all day. They made the car go fast and slow. They had so much fun. When it was time for Sam to go home, he said, "Thank you for letting me play with your new car. I had a great time!" Tom smiled and said, "You're welcome! Let's play again soon!"

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Tom loved to play with his toy. One day,. One day, Tom saw a big park with his mom. He was very. Tom was very happy. At the to play with his. He wanted to. He wanted to play with his toy. He saw a. He saw a. He saw a big, red ball. Tom wanted to. Tom wanted to. He wanted to play with the ball. Tom ran to ball. He threw. He was very happy. But then, something unexpected happened. The ball went. Tom was sad. He looked for. He looked for. The dog had. The dog had the ball. The Tom was happy.. Tom was happy. Tom was happy. He played with the ball.

## 7. "Once upon a time, there was a little boy named Tim"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Tim loved to play with his toy cars. One day, he found a big box in his room. He was very excited to see what was inside. Tim opened the box and found a big, red ball. He was so happy! He played with the ball all day long. But then, he saw a big, scary bug on the floor. Tim was scared and ran to his mom. "Mom, there is a scary bug in my room!" he said. His mom came to see the bug. She saw the bug too. She told Tim, "Don't be scared, Tim. The bug is just a toy. It won't hurt you." Tim felt better and went back to playing with his toy car.

**Normal 16-layer model** (about 34,000 tok/s)

> . Tim had a toy car that he loved to play with. One day, Tim's toy car broke. He was very sad. Tim's mom saw him crying and asked, "Why are you sad, Tim?" Tim showed her the broken toy car. His mom said, "Don't worry, we can fix it." Tim's mom took the toy car and started to fix it. She worked hard and soon, the toy car was as good as new. Tim was so happy and said, "Thank you, Mom!" He played with his toy car all day long.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Tim loved to play with his toy. One day,. One day, he saw a big toy in the store. He was very. Tim was very happy. Tim went to the toy store. Tim asked his. He asked his mom, "Can I have a toy His mom said, said, "Yes, you can have to the store."." Tim was very happy. He played with his new toy day. But then. But then,. Tim played with the toy. He. He was very. Tim was sad. Tim was sad. He went home not have his toy.

## 8. "Once upon a time, there was a little dog named Max"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Max was a very obedient dog. He always did what his owner, Tim, told him to do. One day, Tim and Max went to the park to play. At the park, Tim saw a big tree. He wanted to climb it. Tim said, "Max, be careful! The tree is very high." Max listened to Tim and stayed on the ground. Tim climbed the tree and saw a bird. The bird said, "Hello, Tim! I am a magic bird. I can make your wish come true." Tim was very surprised. He wished for a big ice cream cone. The magic bird made the wish come true. Tim and Max played all day and had lots of fun.

**Normal 16-layer model** (about 34,000 tok/s)

> . Max was a very obedient dog. He always did what his owner, a kind girl named Lily, told him to do. One day, Max and Lily went to the park to play. At the park, Max saw a big tree. He wanted to climb it. Max tried to climb, but he could not. He tried again and again, but he could not climb the tree. Max was sad. Lily saw Max and wanted to help. She said, "Max, I will encourage you to climb the tree." Lily held Max's paw and helped him climb the tree. Max was so happy! They played in the tree all day. Max learned that with a little help, he could do anything.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Max was a play outside in the. One day,. One day, Max saw a big, red ball in. He wanted to. Max wanted to play with the ball. Max ran to to the ball and. Max tried to push the ball with but it was too. He tried and. He tried again and again. Finally ball did not move. Max was sad. He wanted to play with the ball. Max's friend Max saw a big. He found a big stick. Max. Max was happy the ball. Max ball. Max was happy too. They played with the ball ball all day..

## 9. "One day, a little boy named Tim had a white paper"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . He loved his red paper very much. He wanted to show it to his friend, Sam. So, he went to Sam's house to show him the blue paper. "Look, Sam!" said Tim. "I have a red paper. Do you want to see it?" Sam looked at the paper and smiled. "Yes, Tim! I like it a lot. But I think it is not a real paper. It is a fake one." Tim and Sam played with the paper all day. They made a big sun, a house, and a house. They had so much fun. But then, something unexpected happened. The paper started to move! Tim and Sam were very surprised. The paper was not a paper, but a big, friendly dog! The dog wagged its tail and licked Tim's face. Tim and Sam laughed and played with the dog. They had a fun day with their new friend.

**Normal 16-layer model** (about 34,000 tok/s)

> . He wanted to make a big picture for his mom. He took out his crayons and paper. Tim started to draw a big sun, a house, and a tree. He was very happy with his picture. Tim's friend, Sue, came over to play. She saw the picture and said, "Wow, Tim! That's a nice sun!" Tim smiled and said, "Thank you, Sue! I made it with my white paper." They both laughed and played together. Later, Tim's mom came into the room. She saw the picture and said, "Wow, Tim! That's a great sun!" Tim felt proud and happy. He knew that he and Sue would always remember the day they made the picture together.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . He wanted to to draw on the. He wanted to. Tim was very happy. He took to draw a big. He drew a. He drew a big sun, a, and a house. Tim was happy. Tim showed his picture to his friend. She said, "Wow, Tim, Tim! That's a nice picture!" Tim smiled and "Thank you,, "Thank you, Sue!" They drew a big sun. They drew a. They had a lot of fun. Tim and Sue were.

## 10. "Tom and Sam are friends. They like to play soc"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> cer in the park. They have a ball and a kite. They take turns to kick the ball and run. One day, they see a big dog in the park. The dog is brown and furry. It has a long tail and a long tail. It looks friendly. Tom and Sam want to pet the dog. They go near the dog and say hello. The dog wags its tail and licks their faces. Tom and Sam are happy. They want to play with the dog. They throw the ball and the dog runs after it. The dog runs and catches the ball in its mouth. They play with the dog for a long time. They have fun. But then, the dog sees a big dog. The dog is black and furry. It has sharp teeth and claws. It barks and runs towards them. Tom and Sam are scared. They drop their ball and run away. The dog chases them.

**Normal 16-layer model** (about 34,000 tok/s)

> cer in the park. They have a ball and two goals. They take turns to kick the ball and try to score. One day, a big boy comes to the park. He has a mean face and a loud voice. He says, "Give me your ball and go away. I want to play with you." Tom and Sam are scared. They do not want to give their ball and goal. They say, "No, this is our ball and goal. You can't have it. Go away." The big boy gets angry. He tries to grab the ball and goal. Tom and Sam run away. They are sad and angry. They want to play soccer, but the big boy is too strong. They see a big tree. They have an idea. They climb the tree. They are careful. They reach the top. They see the ball and go down. They are happy. They

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> cer in the. They have a a big ball.. They have fun. One day, they see a big. The dog is. The dog is friendly. He wag to play too.. The dog runs. Tom and Sam are scared. They want to play with. They want to. The dog is fast. The dog to the dog.. The dog runs. He runs to the ball. He dog bites the. He runs away. He runs away. Tom and Sam are sad. They. They are sad. They are sad. They want to. They see a. They see a. They see a man. The man is a dog.. The dog is. The dog is friendly. The dog. The dog is. The dog is. The dog is friendly. The dog The dog is nice. The dog is. The dog is friendly. The dog Tom and Sam are. The dog is. The dog is

## 11. "One day, Peter saw something very special flying in the air"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . He ran to his mom and asked, "What is that?" His mom smiled and said, "That's a kite, Peter. It's a kite. It's very special." Peter was so excited. He asked his mom, "Can I fly it?" His mom smiled and said, "Yes, you can try. But be careful, don't go too far." Peter was so excited. He ran outside and started to fly the kite. He was so excited! He ran and ran, and the kite went up in the sky. Peter was so happy. He said, "I'm so glad I could fly the kite!" His mom smiled and said, "I'm glad you had fun, Peter. You're a very brave boy." Peter smiled and said, "I'm so happy!"

**Normal 16-layer model** (about 34,000 tok/s)

> . It was a big, shiny plane. He was so excited and wanted to fly it. He asked his mom if he could go and she said yes. Peter ran to the plane and asked if he could fly it. His mom said yes, but only if he was careful. Peter was so happy and he ran to the plane. He climbed inside and started to fly. He was so excited and he was having so much fun. He flew higher and higher, and he was so happy. But then, something bad happened. The plane started to shake and it started to fall. Peter was scared and tried to fly away, but it was too late. The plane crashed and Peter fell to the ground. He was hurt and he was very sad. His mom was very sad too. She hugged him and said, "I'm sorry, Peter. I should have been more careful." Peter was sad and he knew he would never fly the

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . He was so and saw a big and he wanted to. He was so excited that he ran to climb it.. He ran to. He ran to the top and looked. He was so. He was so. He was so happy. He wanted to climb the tree. He was so. He was so excited! He climbed to climb the tree. He was so. He was so high! He was he was flying!. He was so. He was so happy. He had so happy. He. He was so. He was so happy. He had upon a time,. He was so.

## 12. "Once there was a poor little girl who wanted a pebble."

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> She asked her mom, but her mom said no. The little girl was very sad and she started to cry. She wanted to find a way to get the pebble. One day, she saw a big, shiny pebble in the garden. She was so excited and she ran to it. She grabbed the pebble and ran to the park. When she got there, she saw a big, green frog. The frog said, "I can help you get the pebble if you promise to be nice to me." The little girl was so excited. She said, "Yes please!" The frog gave her the pebble and she was so happy. She thanked the frog and ran home with the pebble. The little girl was so happy that she had been brave enough to get the pebble. She thanked the frog and ran home with her new pebble.

**Normal 16-layer model** (about 34,000 tok/s)

> She asked her mom for one, but her mom said no. The little girl was very sad. She wanted the pebble so badly. She asked her mom again and again, but her mom still said no. The little girl was so sad that she started to cry. She wanted the pebble so badly. She asked her mom again and again, but her mom still said no. The little girl was so sad that she started to cry. She cried and cried until her mom said she could have the pebble. But the little girl was so sad that she never got the pebble. She never got the pebble and she was very sad.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> She asked her mom if she could have she could have it. She was so excited and said yes her mom said no. The little girl. The little girl was so excited. and she was so. She was so. She was so excited to show her to show her mom. She ran around. She was so excited to show her her mom. But. She was so. She was so excited that she forgot to cry. Her. She was so. She was so happy that she had her mom. She. She was so. She was so happy. She had her mom and dad. She was so.

## 13. "Once upon a time, there was a small boy named Tim"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Tim loved to play with his toy cars. One day, he found a big box in his room. He was very excited to see what was inside. Tim opened the box and found a big, red ball. He was so happy! He played with the ball all day long. But then, he saw a big, scary bug on the floor. Tim was scared and ran to his mom. "Mom, there is a scary bug in my room!" he said. His mom came and saw the bug too. She told Tim that the bug was just a toy and it was just a toy. Tim felt better and went back to playing with his toy cars. He was happy again.

**Normal 16-layer model** (about 34,000 tok/s)

> . Tim had a toy car that he loved to play with. One day, Tim's toy car broke. He was very sad. Tim's mom saw him crying and asked, "Why are you sad, Tim?" Tim showed her the broken toy car. His mom said, "Don't worry, we can fix it." Tim's mom took the toy car and started to fix it. She worked hard and soon, the toy car was as good as new. Tim was very happy and said, "Thank you, Mom!" Tim played with his toy car all day long. He was not sad anymore. He learned that when you help others, you can make them happy. And that was the moral of the story: always help others when they need it.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Tim loved to play with his toy. One day,. One day, Tim saw a big park with his mom. He was very. Tim was very happy. At the to play with his saw a big tree. He wanted to climb it. He. He put his, "Be careful. Tim was sad. He wanted to climb the tree.. He wanted to. He wanted to see the tree.. Tim climbed the. He climbed the. He was sad. But he did. He was sad. He was sad. He was sad. The end. a time, there.

## 14. "One day, a little shrimp named Sam had a plan."

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> He wanted to find a new place to play. He swam and swam until he saw a big rock. Sam thought, "This is a good place to hide!" Sam swam to the rock and said, "Hello, rock! I am going to find a new place to play." The rock said, "Okay, Sam. I will be there." Sam went to the big rock and found a big, shiny rock. He was very happy. Sam took the rock to his friend, a little bird named Lily. Lily saw the rock and said, "Wow, Sam! That is a big rock! Let's play with it!" Sam and Lily played with the rock all day. They had so much fun. At the end of the day, Sam said, "Thank you, Lily, for playing with me. I had a great time!" Lily smiled and said, "You're welcome, Sam. I had fun too. Let's play again

**Normal 16-layer model** (about 34,000 tok/s)

> He wanted to find a big, pretty shell to live in. Sam was a very persistent shrimp, and he never gave up. He swam and swam, looking for the perfect shell. Sam met a big fish named Bob. Bob said, "I know where to find a big, pretty shell for you, Sam!" Sam was very happy and said, "Thank you, Bob!" They swam together to find the perfect shell. As they swam, they saw a big, pretty shell. Sam was so happy! But when they tried to get the shell, it was not a shell at all! It was a big, shiny shell. Sam and Bob laughed and swam back home, happy with their new shell.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> He wanted to find a big party for his friends. He. Sam was very excited. He wanted to the party.. Sam went to. He asked his friend, the fish, "Do you. They all said said, "Yes, Sam! Let!" They all went the party, Sam. They played games and had fun.. Sam was very. Sam was happy. Sam was happy too. They all.

## 15. "Once upon a time, there was a little penguin named P"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> ip. Pip lived in a cold place with lots of ice and snow. He had many friends, like the cow, the pig, and the sheep. They all played together and had fun. One day, Pip and his friends found a big, red ball. They wanted to play with it, but they didn't know how to play with it. Pip had an idea. He said, "Let's push the ball together!" So, they pushed the ball and it rolled fast. They laughed and played with the ball all day long. The sun was shining, and the birds were singing. Pip and his friends were very happy. They played until the sun went down. Then, they went back to their homes. Pip and his friends knew they would always be there to play with them.

**Normal 16-layer model** (about 34,000 tok/s)

> ip. Pip was a very happy penguin. He liked to play with his friends in the snow. One day, Pip and his friends were playing a game. They were trying to see who could jump the highest. Pip was very good at jumping. He jumped so high that he touched the sky. His friends clapped and cheered for him. After the game, Pip and his friends were very hungry. They went to a big ice cream shop. They all got yummy ice cream cones. They ate and ate until they were full. Then, they went back to play more games in the snow. Pip and his friends had a fun day together.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> ip. Pip lived in a cold penguin. He lived. He had many friends, but he, the fish and. One day, day, Pip and his friends were. He wanted to. They were all. Pip said, "Let's "Let's play!" His friends said friends agreed. They all played in the. Pip was. Pip was. They played hide and seek. They They had a lot. They had so. They all had fun. At the end of the day, they went back.

## 16. "Once upon a time, there was a little church on a"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> hill. The church was very big and pretty. It had a nice view of the church. The church was very pretty and everyone liked it. One day, a little girl named Lily went to the church with her mom. They saw a man with a big box. The man said, "I have a surprise for you!" Lily was very excited. She wanted to see the surprise. The man opened the door and showed them a big box. Inside the box was a big, colorful ball. Lily and her mom were very surprised. They played with the ball all day. The ball made them very happy. The church was a fun place for everyone.

**Normal 16-layer model** (about 34,000 tok/s)

> hill. The church was very old and needed help. It was a gloomy day, and the sky was gray. A little boy named Tim wanted to help the church. He thought, "I will make the church happy." Tim went to the church and said, "Hello, church! Can I help you?" The church said, "Yes, please! I am sad because I am old and gloomy." Tim was happy to help. He went to the church and started to clean. He cleaned the church and made it look nice. The church was not gloomy anymore. It was happy and bright. The people in the church were happy too. They said, "Thank you, Tim! You are a good helper." Tim smiled and said, "You're welcome! I am happy to help." And they all lived happily ever after.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> big tree. The was very old and. Many people went. The church was very old and had. One day,. One day,. One day, a little boy came to the church.. The bird was. The people in the church were sad. They did not to help the bird. The little boy wanted to help the He wanted to help the bird. He. The bird was happy. The little boy and the bird. The bird was. The bird was happy too. The The bird was happy. The bird was. The bird was happy too. The. The bird and.

## 17. "Once upon a time, there was a big jet. This"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> jet was very fast. It could fly high in the sky. The jet had a friend, a little boy named Tim. Tim loved to watch the jet fly. One day, Tim and the jet went to the park. They saw a big tree. Tim said, "Let's climb the tree!" The jet said, "Yes, let's go!" They climbed up the tree and saw a big, red ball. Tim and the jet played with the ball all day. They had so much fun. When it was time to go home, Tim said, "Thank you, jet, for playing with me." The jet said, "Goodbye, Tim. I had fun too." Tim went home with a big smile on his face.

**Normal 16-layer model** (about 34,000 tok/s)

> jet was very fast. It could fly high in the sky. The jet had a friend named Tim. Tim was a little boy who loved to watch the jet fly. One day, Tim saw the jet in the sky. He was so happy. He wanted to fly like the jet. Tim asked his mom, "Can I fly like the jet?" His mom said, "You can try, but you are a little bit spoiled." Tim tried to fly like the jet. He jumped and flapped his arms. He tried to fly like the jet. But he could not fly. Tim was sad. He wanted to fly like the jet. Then, something unexpected happened. The jet came down and landed on Tim's shoulder. Tim was so happy! He could fly like the jet now. Tim and the jet flew together in the sky. They had so much fun. Tim learned that he could fly, but he needed to be a good friend

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> jet was very fast. It could fly It was a very the sky. One day, the jet saw a big cloud. The bird was was sad. The jet wanted to help the bird. The The jet said,, "I can help you fly high bird was happy. The bird was happy The bird was happy. The jet and jet and the bird. The jet and. The jet and the bird flew high. They were happy. They were happy. The jet was not sad anymore.

## 18. "Once upon a time, there was a boy named Tom."

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> Tom had a toy car that he loved to play with. One day, Tom saw a big, red ball in the yard. He wanted to play with it, but he did not know whose ball it was. Tom asked his mom, "Mom, where did this ball come from?" His mom said, "I don't know, Tom. Let's look for it together." They looked all around the house, but they could not find the ball. Tom was sad, but he did not give up. He knew that if he kept looking, he would find the ball. Finally, Tom found the ball in the yard. He was so happy! He played with the ball all day long. Tom learned that sometimes, when you lose something, you can find something even better.

**Normal 16-layer model** (about 34,000 tok/s)

> Tom had a toy car that he loved to play with. One day, Tom's toy car broke. He was very sad. Tom's mom saw him crying and asked, "Why are you sad, Tom?" Tom showed her the broken toy car. His mom said, "Don't worry, I can fix it for you." Tom's mom took the toy car and fixed it with a special glue. She put the glue on the broken parts and stuck them together. Tom was so happy to see his toy car fixed. He said, "Thank you, Mom!" Tom played with his toy car all day long. He was not sad anymore. Tom and his mom were happy, and they had a fun day together.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> Tom had a big. He liked to to play with his. One day, Tom saw a big park to play.. He wanted to. Tom wanted to play with the ball. Tom saw a. He saw a. He saw a ball. He wanted was a ball.. Tom wanted to. Tom wanted to play with the ball He threw the ball ball. He kicked. He kicked the ball. The ball went far away.. Tom was happy. Tom was sad. He went home the ball. He. He went home. He was happy.

## 19. ""Look out!" shouted Mommy. Little Johnny looked up"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> at the sky. He saw a big, bright star. "Look, Mommy!" he said. "It's a star!" Mommy smiled. "Yes, it is. It's a very special star," she said. Johnny smiled. He was so happy. He wanted to touch the star. He asked Mommy, "Can I touch it?" Mommy smiled. "Yes, you can touch it, but be careful." Johnny touched the star. It felt soft and warm. He smiled and said, "I love it!" Mommy smiled and said, "I'm glad you like it, Johnny."

**Normal 16-layer model** (about 34,000 tok/s)

> and saw a big, white cloud in the sky. He was so excited. "What is that?" he asked. Mommy smiled. "That's a cloud, sweetheart. It's a very special cloud." Johnny was amazed. He wanted to touch it. "Can I touch it?" he asked. Mommy laughed. "No, sweetheart. It's too far away. But you can look at it and enjoy it." Johnny smiled. He was so happy to see the white cloud. He looked up at it and said, "I want to touch it!" Mommy smiled. "Yes, you can touch it. But be careful, it's very special." Johnny reached out and touched the white cloud. It felt so soft and smooth. He smiled and said, "I love the white cloud!"

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> at the sky.. "What is. "What is. "What is that?" asked John. "That's. "That's. "That's a big, round Mommy said. ". "It's. He wanted to see it." John." John was curious. "That's. "That's a very special thing. It's a. "It's. "It's a very special thing said. John was. John was so. He wanted to keep it. He. He asked Mommy. "No,. "It's too expensive. We. "It's. "It's. He wanted to keep it." Mommy Mommy smiled. ". "That's. "That's a very special thing. "But it it. It's. He was happy to have it.". He was happy. He was happy. He was happy.

## 20. "One day, a little girl named Mia found a microphone."

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> She liked to sing and dance. She took the microphone to her room and started to sing. Mia's friend, Tom, came over to play. He saw the microphone and said, "Wow, that's a big microphone! Can I try?" Mia said, "Yes, but be careful. It is very delicate." Tom started to sing, but he was not careful. He dropped the microphone and it broke. Mia was sad and said, "Oh no, my microphone is broken. What do we do?" Tom thought for a moment and said, "Let's fix it together!" They worked together to fix the microphone. They were careful not to break it. Mia and Tom were happy to have their microphone back. They learned that it is important to be careful with things that can break.

**Normal 16-layer model** (about 34,000 tok/s)

> She was very happy. She wanted to sing a song for her friends. Mia was a bit anxious because she did not know how to use the microphone. Mia asked her mom, "Can you help me sing?" Her mom said, "Of course! Let's start with a song." They sang a song together. Mia was very happy. She sang and sang. Her friends heard her and came to listen. They all clapped and danced. Mia was not anxious anymore. She was very happy.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> She was very happy and wanted to sing. Mia wanted to. Mia wanted to sing a song for her friend, Tom. She asked her. She asked her mom, "Can you help me sing?" Tom said, said, "Yes, I can help you." They sang." They went to. They sang a song for the microphone. Mia was happy. Mia and Tom. Mia and Tom sang a song.. They sang songs. They were happy. They were happy.

## 21. "Once upon a time, there was a little boy named Tom"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Tom loved to play with his toy cars. One day, he found a big box in his room. He was very excited to see what was inside. Tom opened the box and found a big, red ball. He was so happy! He played with the ball all day long. But then, he saw a small hole in the ball. Tom thought it was a fun place to hide. Tom put his ball in the hole and went inside. He played and played until he was tired. Then, he went back to his room and took a nap.

**Normal 16-layer model** (about 34,000 tok/s)

> . Tom had a toy car that he loved to play with. One day, Tom's toy car broke. He was very sad. Tom's mom saw him crying and asked, "Why are you sad, Tom?" Tom showed her the broken toy car. His mom said, "Don't worry, I can fix it for you." Tom's mom took the toy car and fixed it with a special glue. She put the glue on the broken parts and stuck them back together. Tom was so happy to see his toy car fixed. He said, "Thank you, Mom!" Tom played with his toy car all day long. He was not sad anymore. Tom and his mom were happy, and they had a fun day together.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Tom loved to play with his toy. One day,. One day, Tom saw a big park with his mom. He was very. Tom was very happy. At the to play with his. He wanted to. He wanted to play with his toy. He saw a. He put his. He saw a big tree. Tom. Tom wanted to. Tom wanted to. He wanted to climb the tree.. Tom climbed the. He put his. He climbed up. He was happy. He was happy. He was happy. He was happy.

## 22. "One day, a gray cat named Tom went for a walk"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . He saw a big tree and wanted to climb it. Tom was very good at climbing trees. He saw a bird in the tree and said, "Hello, bird! Can you help me?" The bird said, "Yes, I can help you. But first, you must help me find my lost toy." Tom agreed and they started to look for the toy. They looked under the trees and behind the bushes. They could not find the toy. Then, something unexpected happened. A big wind came and blew the toy out of the tree. The toy fell down, and the bird was happy. Tom and the bird became good friends. They played together every day.

**Normal 16-layer model** (about 34,000 tok/s)

> . He saw a big tree and wanted to climb it. Tom was very good at climbing trees. He climbed up and up until he was very high. Tom saw a bird in the tree. The bird said, "Hi, Tom! What are you doing?" Tom said, "I am climbing the tree to see the world." The bird said, "I can help you see the world." Tom and the bird became friends. They played together every day. They had lots of fun. Tom was happy to have a friend who could climb trees.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . He saw a big tree and wanted. Tom wanted to. Tom wanted to climb the tree,. He saw a. He saw a. He saw a bird. The bird. The bird was. Tom said,. Tom said, "Hello, bird! I want to The bird said,, "Yes, Tom! I am." Tom was happy. He wanted to. They played together. Then, something something unexpected happened.. The bird said. The bird said, "I am a magic bird. Tom was surprised. Tom was surprised. The magic bird said "I can help. Tom and the. Tom and the magic bird became friends They had fun. fun.

## 23. "Once upon a time, there was a little girl named Lily"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . She had a big, red ball. Lily loved to play with her ball in the park. One day, she saw a boy named Tim. Tim was sad because he had no toys to play with. Lily wanted to help Tim. She said, "I recommend we play with my ball and have fun!" Tim was happy and they played together. They had a lot of fun. But then, a big dog came and took the ball away. Lily and Tim were sad. They wanted their ball back. They looked for the dog and found it near a tree. The dog was playing with the ball! Lily and Tim laughed and played with the dog. They had a fun day at the park.

**Normal 16-layer model** (about 34,000 tok/s)

> . She had a big, red ball. Lily loved to play with her ball in the park. One day, she saw a boy named Tim. Tim had a big, blue ball. Lily wanted to play with Tim's blue ball. Lily went to Tim and said, "Can I play with your blue ball?" Tim said, "Yes, but you have to be careful. My ball is very special to me." Lily was happy and they played together. They had a lot of fun. But then, Lily's ball rolled away. It went into the bushes. Lily and Tim looked for the ball. They found it near a big tree. Lily said, "I will get your ball back." She went into the bushes and got the ball. Tim was happy to have his ball back. They played together and became good friends.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . She loved to play with her toys. One day,. One day, she found a big box in her room. She was very. Lily was very excited. Lily opened the box and found. She opened the. She opened the box and saw many a big, soft. She was very. She played with the ball all day. But then,, Lily's mom. She was very sad. She told not want to stop. Lily was sad. Lily was sad. She wanted to want to make her. She said sorry. She said, "I am sorry. I will not mom hugged her and. Lily learned to be careful with her.

## 24. "Anna and Ben are twins. They like to play outside in"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> the sun. They have a big yard with a swing, a slide and a sandbox. They also have a dog named Spot. Spot is a big, brown dog. He likes to run and jump and bark. One day, Anna and Ben see a big truck on the road. The truck has a sign that says "Do not cross". Anna and Ben are curious. They want to see the truck up close. They run to the truck and look at the truck. The truck stops at a house. The man is a nice man. He has a big bag. He says, "Hello, kids. Do you want to see my truck?" Anna and Ben nod. They are curious. The man opens the truck. He shows them the boxes. He says, "These are my toys. You can play with them. But you have to be careful. The truck is not a toy. It is for the truck. It is not

**Normal 16-layer model** (about 34,000 tok/s)

> the snow. They make a big snowman with a hat and a scarf. They give him a carrot nose and two rocks for eyes. "Look, our snowman is so nice!" Anna says. "Yes, he is. But he is also very cold. We need to warm him up." Ben says. They run to the house and find a big blanket. They wrap the blanket around the snowman and give him a hug. "Here, Mr. Snowman, you are warm now. We will make you a new friend." Anna says. "Thank you, Anna and Ben. You are very kind. We love you." The snowman says. They hug the snowman and smile. They are happy. They love their snowman.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> the sun. They have a big yard a big tree with. They want to climb the tree and the tree. ". "Let's the tree!" Ben says. "It to the tree and and climbs up. "OK, Ben!" Anna says. They run to. They run to tree and start to climb. They see happy and proud.. They are happy. They are happy. But then, a loud noise.. It is a. It is a big dog. The is angry. It. It is angry. It is angry. It wants to Ben. It wants. "Help!". They run away. They run away. They run to. They run to. They are safe. They are safe. They are safe. They are safe. They are safe. They are happy. They are friends. They are happy. They are happy.

## 25. "Ben and Mia liked to travel in their backyard. They had"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> a big yard with many trees and flowers. They liked to play in the park, the slide and the sandbox. One day, they saw a big hill with a lot of rocks. They wanted to climb it and see what was on the other side. They asked their mom if they could go. Mom said yes, but they had to be careful and stay close. She said they had to be careful and not go too far. Ben and Mia nodded and ran to the hill. They started to climb the hill, holding hands. They saw many things on the way: trees, flowers, birds, and bugs. They also saw a big pond with ducks and fish. They also saw a big pond with ducks and fish. They saw a big pond with ducks and fish. They saw a big pond with ducks and fish. They saw a duck with a long neck and a yellow duck. They saw a big fish with a long neck and a long tail

**Normal 16-layer model** (about 34,000 tok/s)

> a big box that they used as a car. They put their toys and books inside the box and pretended to drive to different places. One day, they saw a big truck on the street. It was carrying a lot of boxes. Ben and Mia ran to the truck and asked the driver if they could help. The driver said yes, but they had to be careful. He said the boxes were heavy and the truck was very heavy. Ben and Mia nodded and followed the driver. They saw many boxes on the sidewalk. Some were big, some were small, some were red, some were blue. Ben and Mia wanted to help the driver. They asked him if they could help him. The driver said yes, but they had to be careful. He said the boxes were heavy and the truck was heavy. He said they had to hold the boxes tight and not drop them. Ben and Mia took the boxes and walked to the truck.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> a big yard with a big yard.. They also had to look for bugs and bugs. One day, they saw a big hole in. One day, they saw a big hole in the hole. They wanted to. They wanted to see what was inside. They looked around hole. They saw hole. They saw a big hole.. They were scared. They were scared. They were scared. They wanted to the hole. They. They saw a. They saw a hole. It was was a bear.. It was a. It was a bear. The bear was sleeping. It. It was a. It was a bear. The bear Mia were scared.. It was a. It was a bear. The bear was a bear.. It was a. It wanted to eat them. It Mia were scared.. They wanted to. They wanted to run away. But They wanted to go. They ran to. They wanted to

## 26. "One day, a little girl named Jane went to her books"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> helf. She saw a big book with many pages. Jane wanted to read the book, but she was too small to reach it. She tried to jump, but she could not reach it. Jane felt sad. Jane's friend, Tom, came to help her. He said, "I can help you, Jane." Tom was tall and could reach the book. He got the book for Jane. Jane was very happy. She said, "Thank you, Tom!" They sat down and read the book together. They had a lot of fun. Jane was not nervous anymore. She was happy to read the book with her friend Tom.

**Normal 16-layer model** (about 34,000 tok/s)

> helf. She wanted to find a book to read. She looked at all the books and saw a big, red book. Jane was very happy. Jane tried to open the book, but it was too hard. She asked her mom for help. Her mom said, "Let's try together." They both tried to open the book, but it was still too hard. Jane was sad. Then, Jane's big brother, Tom, came into the room. He saw Jane and her mom trying to open the book. Tom said, "I can help you." He opened the book for Jane. Jane was so happy. She said, "Thank you, Tom!" They all sat down and read the big, red book together.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> case. She saw. She saw a bookshelf.. Jane liked to read the books.. She opened the books. She saw. Jane saw a book. The book was a novel.. She wanted to. She wanted to read it. Jane. Jane opened the. She read the. She read the words. She read was happy. She. She read the. She read the novel. Jane was was happy.

## 27. "Once upon a time, there was a big dog named Max"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Max was a very good dog. He liked to play with his ball and run in the park. One day, Max saw a big ball. He wanted to play with it. Max ran to the ball and tried to bite it. But the ball was not a ball. It was a big, round ball! Max was surprised. He did not know that balls could bounce. Max and the ball played together. They had lots of fun. Max was happy he found the big ball. Now, Max and the ball are best friends.

**Normal 16-layer model** (about 34,000 tok/s)

> . Max was a very good dog. He liked to help his family. One day, Max saw a little cat stuck in a tree. The cat was scared and needed help. Max wanted to help the cat. He tried to climb the tree, but he was too big. Max felt ashamed. He did not want to give up. He thought of a plan. Max found a long stick and used it to help the cat. The cat was happy and thanked Max. Max felt good. He knew he did a good thing. The cat's family was proud of him. Max learned that it is good to help others. And that was the moral of the story.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Max was a play with his ball. He would run. One day, Max saw a big cat. The cat. He wanted to. Max wanted to play with the cat. Max said, cat did not want. The cat was scared. Max did not want to play. Max had an. Max had an idea. He would to the cat,. The cat liked cat liked the ball. Max and the cat played with the. The cat was. The cat was happy. Max and Max and the cat. Max and the. Max and the cat played together. They were happy.. They were happy.

## 28. "One day, a polite cat named Max went for a walk"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . He saw a big tree and wanted to climb it. Max tried to climb the tree, but he was too small. He felt sad. A little bird saw Max and asked, "Why are you sad, Max?" Max said, "I want to climb the tree, but I can't." The bird said, "I can help you. I can fly up and get the leaves for you." Max was happy and said, "Thank you, bird!" Max and the bird went to the tree. Max climbed up the tree and saw the bird. The bird said, "Thank you, Max!" Max was happy too. They became good friends and played together every day.

**Normal 16-layer model** (about 34,000 tok/s)

> . Max saw a big tree and wanted to climb it. He jumped and climbed up the tree. Max was very happy. Max saw a bird in the tree. The bird said, "Hi, Max! Do you want to play with me?" Max said, "Yes, let's play!" They played together and had lots of fun. Then, something unexpected happened. Max found a big box in the tree. Max and the bird looked at the box. They opened it and found a lot of toys inside. Max and the bird played with the toys and had even more fun.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . He saw a big tree and wanted. Max was very. Max wanted to climb the tree.. He saw a. He saw a. Max saw a bird. The bird said, "Hi. Max said,. Max wanted to be friends with the The bird said, "Okay, but. Max was sad. He wanted to know what to do. Max and the. The bird said, "I can be friends." Max." Max and the. They played together. They had fun.

## 29. "Jen and Ben are twins. They like to watch TV after"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> lunch. They watch cartoons on TV. They watch funny animals and colors. They laugh and clap. One day, Mom says, "We are going to the park. You can play on the swings and the slide. You can play with the ball and the slide. But be careful and stay close to me." Jen and Ben say, "OK, Mom. We will be good." They run to the slide. They take turns to go down. They laugh and have fun. But then, they hear a loud noise. It is a big dog. The dog is barking. The dog is big and loud. It barks and runs at the slide. The dog wants to play too. The dog runs to the slide. It jumps on the slide. It jumps on the slide. The dog bites the slide. The slide breaks. The dog runs away. Jen and Ben are sad. They cry. They say, "Oh no

**Normal 16-layer model** (about 34,000 tok/s)

> school. They watch cartoons and animals and songs. They laugh and clap and have fun. One day, Mom says, "It is time to go to the park. You can play on the swings and the slide and the sandbox. But be careful and stay close to me." Jen and Ben say, "OK, Mom. We will be careful and stay close to you." They put on their shoes and coats and run to the door. Mom says, "Wait for me. I have to go to the store. You can play on the swings and the slide later." Jen and Ben say, "Okay, Mom. We will be good." They go to the park and have fun. They swing and slide and run and laugh. They see a big dog. The dog is brown and furry and has a long tail. The dog barks and runs to them. Jen and Ben are scared. They say, "Mom, help!

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> lunch. They have to watch TV after. They want to. They want to watch TV. But. "Mom,. They see a. She says it is time to go. It is fun. "No,. "No, we are not done to go. It. "Mom,. "No, we want to watch to watch TV.. "No,. "No, we are not done to watch TV.. You are not. You have to wait. You have Mom says. ". "But we. They are sad. We want to watch TV. We. "Me too. "No, we are not done to watch TV.. You are not. We want to watch TV." Mom says. Mom s. She is not. She is not happy. She is, you are being. She is not. She is not happy. She is, you are being. You are being. You have to

## 30. "Once upon a time, there was a young boy named Tim"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Tim loved to play with his toy cars. One day, he found a big box in his room. He was very excited to see what was inside. Tim opened the box and found a new toy car inside. He was so happy! He played with the car all day long. But then, he saw that the car was not moving. It was broken. Tim was sad. He wanted to fix the car, but he didn't know how. Tim's mom saw him and knew what to do. She took the car and fixed it. She fixed the car, and it was as good as new. Tim was so happy and played with his new car all day long.

**Normal 16-layer model** (about 34,000 tok/s)

> . Tim loved to play with his toy cars. One day, he found a big box in his room. He was very excited to see what was inside. Tim opened the box and found a new toy car. It was red and shiny. He was so happy! He played with the car all day long. He made the car go fast and slow, and he made it jump over his other cars. At night, Tim put the car next to his bed. He was very tired from playing all day. He went to bed and had sweet dreams. Tim knew that tomorrow, he would play with his new car again.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Tim loved to play with his toy. One day,, he saw a big, red ball. He wanted to was very happy and. Tim wanted to play with the ball ball. He asked. He asked his. He tried to kick the ball, but it was too. Tim was sad. Tim was sad. He wanted to play with the ball. He asked his. He asked his mom for help.. His mom said. Tim was happy. Tim was happy. He played with the ball all day.

## 31. "Once upon a time, there was a little boy named Tim"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Tim loved to play with his toy cars. One day, he found a big box in his room. He was very excited to see what was inside. Tim opened the box and found a big, red ball. He was so happy! He played with the ball all day long. But then, he saw a big, scary bug on the floor. Tim was scared and ran to his mom. "Mom, there is a scary bug in my room!" he said. His mom came to see the bug. She saw the bug too. She told Tim, "Don't be scared, Tim. The bug is just a toy. It won't hurt you." Tim felt better and went back to playing with his toy car.

**Normal 16-layer model** (about 34,000 tok/s)

> . Tim loved to play with his toy cars. One day, he found a big, shiny car in his toy box. It was a new car, and he was very happy. Tim wanted to show his new car to his friend, Sam. He went to Sam's house and said, "Look at my new car! It's so shiny and new!" Sam looked at the car and said, "Wow! That's a nice car. Can I play with it too?" Tim thought for a moment and said, "Okay, but we have to be careful. It's my favorite car." They played with the car all day, making it go fast and slow. They had so much fun together. At the end of the day, Tim and Sam were tired but happy. They learned that sharing and playing together was more fun than playing alone. The moral of the story is that sharing and playing together can make everyone happy.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Tim loved to play with his toy. One day,. One day, Tim saw a big toy in the store. He was very. Tim was very happy. Tim went to the toy store. Tim asked his. He asked his mom, "Can I have a toy His mom said, said, "Yes, you can have to the store."." Tim was very toy. He played with his new toy day. He was. But then,. He played with the toy. He. Tim was sad. Tim was sad. Tim was sad. He went home not have a toy.

## 32. "Once upon a time, there was a young puppy named Buddy"

**Hierarchical, closed-loop** (about 100,000 tok/s on four chips)

> . Buddy loved to play with his ball. One day, Buddy saw a big, red ball in the yard. He wanted to play with it, but he was too small to reach it. Buddy had an idea. He would ask his friend, a tall giraffe named Gina, to help him. Gina was a good friend and wanted to help Bobo. She said, "I can help you, Bobo!" She used her long nose to reach the ball. Bobo was so happy! He wagged his tail and barked. He played with the ball all day long. Bobo and Lily played with the ball all day long. They were very happy and had lots of fun.

**Normal 16-layer model** (about 34,000 tok/s)

> . Buddy was a very happy puppy who loved to play with his friends. One day, Buddy and his friends were playing in the park. They were running and jumping, having lots of fun. Suddenly, Buddy saw a big ball. He wanted to play with it, but he didn't know how to get it. Buddy tried to jump and reach the ball, but he couldn't. He felt sad and started to cry. His friends saw him crying and came to help. They all tried to get the ball together, but it was still too high. Then, a big bird flew down from the sky. The bird saw Buddy and his friends and wanted to help. The bird flew up and pushed the ball down. Buddy and his friends were so happy! They thanked the bird and played with the ball all day long. The bird became their new friend, and they all had lots of fun together.

**Hierarchical, fast mode** (about 145,000 tok/s; shown to make the quality cost visible)

> . Buddy loved to play with his friends. He loved to. One day, Buddy and his friends park to play with. He wanted to. Buddy wanted to play with his friends. He asked his. He saw a. He saw a big tree. Buddy. Buddy wanted to. Buddy wanted to. Buddy wanted to play with the tree. He tried to. He jumped and. Buddy was sad. He did not. He wanted to. Buddy was sad. Buddy was sad. He went home play with the ball. He saw a. He was happy. Buddy played with the tree. He. Buddy was happy. Buddy was happy.
