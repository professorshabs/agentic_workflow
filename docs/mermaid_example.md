# Simple Mermaid Diagram Example

This file contains a simple Mermaid diagram showing a basic user authentication flow.

```mermaid
sequenceDiagram
    autonumber
    actor User as User
    participant Frontend as Web Frontend
    participant API as Backend API
    participant DB as Database

    User->>Frontend: Enter Credentials
    Frontend->>API: POST /login (user, pass)
    API->>DB: Query User Record
    DB-->>API: User Data (or null)

    alt Valid Credentials
        API-->>Frontend: 200 OK (JWT Token)
        Frontend-->>User: Redirect to Dashboard
    else Invalid Credentials
        API-->>Frontend: 401 Unauthorized
        Frontend-->>User: Show Error Message
    end
```
