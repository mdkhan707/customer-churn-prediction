import type { Metadata } from "next";
import "./globals.css";
import Nav from "@/components/Nav";

export const metadata: Metadata = {
  title: "ChurnScope — Customer Churn Prediction & Analysis",
  description:
    "End-to-end churn analytics on the IBM Telco dataset: data cleaning, statistical analysis, model comparison and an interactive churn-risk predictor.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans antialiased">
        <Nav />
        <main className="mx-auto max-w-6xl px-5 pb-20 pt-8">{children}</main>
        <footer className="border-t border-line py-6 text-center text-xs text-muted">
          ChurnScope · IBM Telco Customer Churn dataset (7,043 customers) · scikit-learn model running in your browser
        </footer>
      </body>
    </html>
  );
}
