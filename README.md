0.0.1

This is a basic learning of a tokenizer.
tokenizer should turn it into integer IDs, then recover the exact message from those IDs.

Byte level Tokenizer.

ID,Token,Purpose

256,PAD,Fill shorter sequences when building a batch  
257,BOS,Start a conversation  
258,USER,introduce a user message  
259,ASSISTANT,introduce an assistant reply  
260,EOS,End of a cpmpleted message  
